"""Navigasi titik tengah (midpoint) dari pasangan waypoint gate Mission Planner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import sys
import time

from pymavlink import mavutil

import config
from boat_controller import BoatController, BoatError

mavlink = mavutil.mavlink


@dataclass(frozen=True)
class Waypoint:
    """Representasi satu waypoint GPS (derajat)."""

    seq: int
    lat: float
    lon: float
    alt: float = 0.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Hitung jarak permukaan bumi antar dua titik GPS dalam meter."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def compute_gate_midpoints(waypoints: list[Waypoint]) -> list[Waypoint]:
    """Pasangkan waypoint (1-2, 3-4, 5-6, ...) lalu hitung titik tengah tiap gate."""
    if len(waypoints) < 2:
        raise BoatError("Minimal harus ada 2 waypoint (1 pasang gate) di Mission Planner.")
    if len(waypoints) % 2 != 0:
        raise BoatError(
            f"Jumlah waypoint NAV ada {len(waypoints)} (ganjil). "
            "Buat waypoint berpasangan (1-2, 3-4, 5-6, ...) untuk setiap gate."
        )

    midpoints: list[Waypoint] = []
    for gate_idx in range(len(waypoints) // 2):
        wp_a = waypoints[2 * gate_idx]
        wp_b = waypoints[2 * gate_idx + 1]
        midpoints.append(
            Waypoint(
                seq=gate_idx + 1,
                lat=(wp_a.lat + wp_b.lat) / 2.0,
                lon=(wp_a.lon + wp_b.lon) / 2.0,
                alt=(wp_a.alt + wp_b.alt) / 2.0,
            )
        )
    return midpoints


def _recv_mission_msg(boat: BoatController, expected_types: tuple[str, ...], timeout: float):
    """Tunggu pesan protokol mission tertentu sambil tetap memproses heartbeat."""
    batas = time.monotonic() + timeout
    while time.monotonic() < batas:
        sisa = max(0.01, min(0.25, batas - time.monotonic()))
        msg = boat.mav.recv_match(blocking=True, timeout=sisa)
        if msg is None:
            continue
        if msg.get_srcSystem() != boat.sysid:
            continue
        mtype = msg.get_type()
        if mtype in expected_types:
            return msg
        boat._process_msg(msg)
    return None


def download_mission_waypoints(
    boat: BoatController, timeout: float = 10.0
) -> tuple[Waypoint | None, list[Waypoint]]:
    """Ambil daftar waypoint yang sudah di-Write ke Mission Planner / SITL."""
    count_msg = None
    for _ in range(3):
        boat.mav.mav.mission_request_list_send(boat.sysid, boat.compid)
        count_msg = _recv_mission_msg(boat, ("MISSION_COUNT",), timeout=timeout / 3.0)
        if count_msg is not None:
            break

    if count_msg is None:
        raise BoatError("Gagal membaca jumlah waypoint dari SITL/kapal (timeout MISSION_COUNT).")

    total = int(count_msg.count)
    home: Waypoint | None = None
    nav_waypoints: list[Waypoint] = []

    for seq in range(total):
        item = None
        for _ in range(3):
            boat.mav.mav.mission_request_int_send(boat.sysid, boat.compid, seq)
            msg = _recv_mission_msg(boat, ("MISSION_ITEM_INT", "MISSION_ITEM"), timeout=3.0)
            if msg is not None and int(msg.seq) == seq:
                item = msg
                break

        if item is None:
            raise BoatError(f"Timeout membaca waypoint ke-{seq} dari SITL/kapal.")

        if item.get_type() == "MISSION_ITEM_INT":
            lat, lon = item.x / 1e7, item.y / 1e7
        else:
            lat, lon = float(item.x), float(item.y)
        wp = Waypoint(seq=seq, lat=lat, lon=lon, alt=float(item.z))

        if seq == 0:
            home = wp
        elif item.command == mavlink.MAV_CMD_NAV_WAYPOINT:
            nav_waypoints.append(wp)

    boat.mav.mav.mission_ack_send(boat.sysid, boat.compid, mavlink.MAV_MISSION_ACCEPTED)
    return home, nav_waypoints


def upload_midpoint_mission(
    boat: BoatController,
    home: Waypoint | None,
    midpoints: list[Waypoint],
    timeout: float = 15.0,
) -> None:
    """Tulis ulang misi ArduPilot dengan daftar waypoint titik tengah gate."""
    base_home = home or Waypoint(seq=0, lat=midpoints[0].lat, lon=midpoints[0].lon, alt=0.0)
    items = [base_home] + [
        Waypoint(seq=i, lat=wp.lat, lon=wp.lon, alt=wp.alt)
        for i, wp in enumerate(midpoints, start=1)
    ]

    boat.mav.mav.mission_count_send(boat.sysid, boat.compid, len(items))
    batas = time.monotonic() + timeout
    while time.monotonic() < batas:
        msg = _recv_mission_msg(
            boat,
            ("MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"),
            timeout=batas - time.monotonic(),
        )
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "MISSION_ACK":
            if msg.type != mavlink.MAV_MISSION_ACCEPTED:
                raise BoatError(f"Upload misi ditolak (MAV_MISSION_RESULT={msg.type}).")
            print(f"Upload selesai: {len(midpoints)} waypoint titik tengah tersimpan di kapal/SITL.")
            return

        req_seq = int(msg.seq)
        if not (0 <= req_seq < len(items)):
            raise BoatError(f"Index waypoint diminta di luar batas: {req_seq}.")
        wp = items[req_seq]
        boat.mav.mav.mission_item_int_send(
            boat.sysid,
            boat.compid,
            req_seq,
            mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            mavlink.MAV_CMD_NAV_WAYPOINT,
            1 if req_seq == 1 else 0,
            1,
            0.0,
            0.0,
            0.0,
            0.0,
            int(round(wp.lat * 1e7)),
            int(round(wp.lon * 1e7)),
            float(wp.alt),
        )

    raise BoatError("Timeout saat upload waypoint titik tengah ke SITL/kapal.")


def run_guided_midpoints(
    boat: BoatController,
    midpoints: list[Waypoint],
    radius_m: float = 2.0,
) -> None:
    """Gerakkan kapal dalam mode GUIDED menuju setiap titik tengah gate berurutan."""
    boat.prepare_guided_arm()
    total = len(midpoints)

    for idx, target in enumerate(midpoints, start=1):
        print(f"Menuju tengah Gate {idx}/{total}: ({target.lat:.7f}, {target.lon:.7f})")
        # Kirim target cukup sekali per gate agar S-curve planner ArduPilot tidak ter-reset tiap detik.
        boat.send_goto_global(target.lat, target.lon, target.alt)
        last_log = 0.0

        while True:
            telemetry = boat.poll(check_guided=True)
            now = time.monotonic()

            if telemetry.lat is not None and telemetry.lon is not None:
                dist = haversine_m(telemetry.lat, telemetry.lon, target.lat, target.lon)
                if now - last_log >= 1.0:
                    print(
                        f"  Gate {idx}/{total} | jarak={dist:.1f} m | "
                        f"spd={telemetry.groundspeed:.1f} m/s | hdg={telemetry.heading} deg"
                    )
                    last_log = now
                if dist <= radius_m:
                    print(f"Gate {idx}/{total} tercapai (jarak {dist:.1f} m <= {radius_m:.1f} m)!")
                    break

            time.sleep(0.1)

    print("Semua titik tengah gate telah dilewati!")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ambil waypoint berpasangan dari Mission Planner dan arahkan kapal ke titik tengahnya."
    )
    parser.add_argument("--port", default=config.ALAMAT, help="Alamat MAVLink (mis. tcp:127.0.0.1:5762 atau COM5)")
    parser.add_argument("--baud", type=int, default=config.BAUD, help="Baud rate jika memakai port serial")
    parser.add_argument("--radius", type=float, default=2.0, help="Radius tercapai titik tengah gate (meter)")
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="Upload waypoint titik tengah kembali ke Mission Planner (mode AUTO) tanpa menggerakkan kapal",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hanya baca waypoint dari Mission Planner dan tampilkan koordinat titik tengahnya",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    boat = BoatController(alamat=args.port, baud=args.baud)
    exit_code = 0

    try:
        boat.connect()
        home, nav_waypoints = download_mission_waypoints(boat)
        print(f"Ditemukan {len(nav_waypoints)} waypoint NAV di Mission Planner:")
        for i, wp in enumerate(nav_waypoints, start=1):
            print(f"  WP{i}: lat={wp.lat:.7f}, lon={wp.lon:.7f}")

        midpoints = compute_gate_midpoints(nav_waypoints)
        print(f"Hasil {len(midpoints)} titik tengah gate:")
        for i, mid in enumerate(midpoints, start=1):
            print(f"  Tengah Gate {i} (WP{2*i-1} & WP{2*i}): lat={mid.lat:.7f}, lon={mid.lon:.7f}")

        if args.dry_run:
            return 0

        if args.upload_only:
            upload_midpoint_mission(boat, home, midpoints)
            print("Di Mission Planner tab PLAN klik 'Read' untuk melihat titik tengah, lalu jalankan mode AUTO.")
            return 0

        run_guided_midpoints(boat, midpoints, radius_m=args.radius)
    except KeyboardInterrupt:
        print("\nDihentikan dengan Ctrl+C.")
        exit_code = 130
    except (BoatError, OSError) as exc:
        print(f"GAGAL: {exc}")
        exit_code = 1
    finally:
        boat.safe_stop_and_close()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
