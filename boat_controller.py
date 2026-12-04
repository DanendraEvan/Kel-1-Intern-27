"""Kontroler MAVLink non-blocking untuk kapal ArduPilot Rover/Boat via Mission Planner SITL atau Pixhawk."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time

from pymavlink import mavutil

import config

mavlink = mavutil.mavlink

# type_mask 1511: pakai kecepatan vx dan yaw_rate di frame BODY_NED (abaikan posisi, akselerasi, yaw)
MASK_KECEPATAN_DAN_YAW_RATE = 1511


class BoatError(Exception):
    """Error khusus komunikasi atau pengamanan kapal."""


@dataclass
class BoatTelemetry:
    """Ringkasan status kapal terbaru untuk ditampilkan di HUD."""

    mode: str = "UNKNOWN"
    armed: bool = False
    groundspeed: float = 0.0
    heading: int = 0
    battery_v: float | None = None
    lat: float | None = None
    lon: float | None = None


def is_serial_port(address: str) -> bool:
    """True jika alamat berupa port serial (COMx di Windows atau /dev/... di Linux)."""
    return re.fullmatch(r"COM\d+", address, re.IGNORECASE) is not None or address.startswith("/dev/")


def cek_batas(maju: float, belok: float = 0.0) -> None:
    """Tolak nilai NaN, tak hingga, atau di luar batas aman config."""
    if not (math.isfinite(maju) and abs(maju) <= config.BATAS_KECEPATAN):
        raise BoatError(f"Kecepatan {maju} melewati batas aman {config.BATAS_KECEPATAN} m/s.")
    if not (math.isfinite(belok) and abs(belok) <= config.BATAS_BELOK):
        raise BoatError(f"Yaw rate {belok} melewati batas aman {config.BATAS_BELOK} deg/s.")


def konfirmasi_gerak(alamat: str) -> None:
    """Minta konfirmasi manual sebelum arm jika koneksi bukan TCP (mungkin kapal asli)."""
    if alamat.startswith("tcp:"):
        return
    print("PERINGATAN: Target bukan TCP simulasi — thruster kapal asli bisa berputar.")
    if input("Area aman dan RC siap? Ketik YA: ").strip() != "YA":
        raise BoatError("Dibatalkan oleh pengguna.")


class BoatController:
    """Pembungkus pymavlink yang mendukung loop kamera real-time tanpa blocking."""

    def __init__(self, alamat: str = config.ALAMAT, baud: int = config.BAUD, timeout: float = 15.0) -> None:
        self.alamat = alamat
        self.baud = baud
        self.timeout = timeout

        self.mav = None
        self.sysid = 0
        self.compid = 0
        self.telemetry = BoatTelemetry()
        self._last_heartbeat = time.monotonic()
        self._armed_by_program = False
        self._closed = False

    def connect(self) -> None:
        """Buka link MAVLink dan tunggu HEARTBEAT ArduPilot Rover/Boat."""
        print(f"Menghubungkan ke {self.alamat} ...")
        try:
            if is_serial_port(self.alamat):
                self.mav = mavutil.mavserial(self.alamat, baud=self.baud)
            else:
                self.mav = mavutil.mavlink_connection(
                    self.alamat, baud=self.baud, source_system=config.ID_PROGRAM
                )
        except Exception as exc:
            raise BoatError(
                f"Tidak bisa membuka {self.alamat}: {exc}. "
                "Pastikan Mission Planner SITL berjalan (port 5762) atau port serial tidak dipakai aplikasi lain."
            ) from exc

        self.mav.handle_eof = self._on_disconnect
        self.mav.handle_disconnect = self._on_disconnect

        batas = time.monotonic() + self.timeout
        while time.monotonic() < batas:
            msg = self.mav.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if msg and msg.autopilot == mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA:
                if msg.type not in (mavlink.MAV_TYPE_SURFACE_BOAT, mavlink.MAV_TYPE_GROUND_ROVER):
                    raise BoatError(f"Kendaraan bertipe {msg.type}, bukan ArduPilot Rover/Boat.")
                self.sysid = msg.get_srcSystem()
                self.compid = msg.get_srcComponent()
                self.mav.target_system = self.sysid
                self.mav.target_component = self.compid
                self._update_heartbeat(msg)
                print(f"Terhubung: system={self.sysid}, mode={self.telemetry.mode}")
                self._request_telemetry()
                return

        self.close()
        raise BoatError("Tidak ada HEARTBEAT dari ArduPilot. Cek Mission Planner SITL dan port.")

    def _on_disconnect(self) -> None:
        raise BoatError("Koneksi ke SITL/kapal terputus.")

    def _update_heartbeat(self, msg) -> None:
        self.telemetry.mode = mavutil.mode_string_v10(msg)
        self.telemetry.armed = bool(msg.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        self._last_heartbeat = time.monotonic()

    def _process_msg(self, msg) -> str | None:
        if msg is None or msg.get_srcSystem() != self.sysid:
            return None
        mtype = msg.get_type()
        if mtype == "HEARTBEAT" and msg.get_srcComponent() == self.compid:
            self._update_heartbeat(msg)
        elif mtype == "VFR_HUD":
            self.telemetry.groundspeed = float(msg.groundspeed)
            self.telemetry.heading = int(msg.heading)
        elif mtype == "SYS_STATUS":
            volt = msg.voltage_battery
            self.telemetry.battery_v = None if volt == 65535 else volt / 1000.0
        elif mtype == "GLOBAL_POSITION_INT":
            self.telemetry.lat = msg.lat / 1e7
            self.telemetry.lon = msg.lon / 1e7
        elif mtype == "STATUSTEXT":
            print(f"  [kapal] {msg.text}")
        return mtype

    def poll(self, check_guided: bool = True) -> BoatTelemetry:
        """Baca semua pesan MAVLink yang masuk tanpa memblokir loop kamera."""
        if self.mav is None:
            raise BoatError("Koneksi belum dibuka.")

        while (msg := self.mav.recv_match(blocking=False)) is not None:
            self._process_msg(msg)

        if time.monotonic() - self._last_heartbeat > config.BATAS_HEARTBEAT:
            raise BoatError("Koneksi putus: heartbeat berhenti.")

        if check_guided:
            if self.telemetry.mode != "GUIDED":
                raise BoatError(
                    f"Mode berubah ke {self.telemetry.mode} (diambil alih operator). Program berhenti."
                )
            if not self.telemetry.armed:
                raise BoatError("Kapal DISARMED. Program berhenti.")

        return self.telemetry

    def _read_blocking(self, expected_type: str | None = None, timeout: float = 1.0):
        batas = time.monotonic() + timeout
        while True:
            sisa = batas - time.monotonic()
            msg = self.mav.recv_match(blocking=True, timeout=max(sisa, 0.005))
            mtype = self._process_msg(msg)
            if expected_type and mtype == expected_type:
                return msg
            if time.monotonic() - self._last_heartbeat > config.BATAS_HEARTBEAT:
                raise BoatError("Koneksi putus: heartbeat berhenti.")
            if time.monotonic() >= batas:
                return None

    def _send_command(self, command: int, *params: float, attempts: int = 5) -> None:
        self.poll(check_guided=False)
        padded = [float(p) for p in params] + [0.0] * (7 - len(params))
        for attempt in range(attempts):
            self.mav.mav.command_long_send(self.sysid, self.compid, command, attempt, *padded)
            batas = time.monotonic() + 1.0
            while time.monotonic() < batas:
                ack = self._read_blocking("COMMAND_ACK", batas - time.monotonic())
                if ack and ack.command == command:
                    if ack.result != mavlink.MAV_RESULT_ACCEPTED:
                        name = mavlink.enums["MAV_RESULT"][ack.result].name
                        raise BoatError(f"Perintah {command} ditolak: {name}.")
                    return
        raise BoatError(f"Perintah {command} tidak dijawab.")

    def _request_telemetry(self, hz: float = 4.0) -> None:
        for msg_id in (
            mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
            mavlink.MAVLINK_MSG_ID_VFR_HUD,
            mavlink.MAVLINK_MSG_ID_SYS_STATUS,
        ):
            self._send_command(mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, 1e6 / hz)

    def _wait_until(self, condition, timeout: float, error_msg: str) -> None:
        batas = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > batas:
                raise BoatError(error_msg)
            self._read_blocking("HEARTBEAT", 1.0)

    def set_mode(self, mode_name: str) -> None:
        mode_id = self.mav.mode_mapping().get(mode_name)
        if mode_id is None:
            raise BoatError(f"Mode {mode_name} tidak dikenal.")
        self._send_command(
            mavlink.MAV_CMD_DO_SET_MODE,
            mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id,
        )
        self._wait_until(lambda: self.telemetry.mode == mode_name, 5.0, f"Gagal pindah ke mode {mode_name}.")
        print(f"Mode: {mode_name}")

    def arm(self, timeout: float = 60.0) -> None:
        if self.telemetry.armed:
            self._armed_by_program = True
            return
        batas = time.monotonic() + timeout
        while True:
            try:
                self._send_command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
                break
            except BoatError:
                if time.monotonic() > batas:
                    raise BoatError("Gagal arm. Cek pesan PreArm di Mission Planner.") from None
                print("Belum bisa arm (menunggu EKF/GPS), mencoba lagi ...")
                self._read_blocking(timeout=2.0)

        self._armed_by_program = True
        self._wait_until(lambda: self.telemetry.armed, 5.0, "Status ARMED tidak terkonfirmasi.")
        print("ARMED: kapal siap bergerak!")

    def prepare_guided_arm(self) -> None:
        """Konfirmasi keamanan, pindah ke GUIDED, dan arm kapal."""
        konfirmasi_gerak(self.alamat)
        self.set_mode("GUIDED")
        self.arm()

    def send_velocity(self, forward_speed: float, yaw_rate: float = 0.0) -> None:
        """Kirim perintah kecepatan maju (m/s) dan yaw rate (deg/s, + kanan) di frame BODY_NED."""
        cek_batas(forward_speed, yaw_rate)
        self.poll(check_guided=True)
        self.mav.mav.set_position_target_local_ned_send(
            0,
            self.sysid,
            self.compid,
            mavlink.MAV_FRAME_BODY_NED,
            MASK_KECEPATAN_DAN_YAW_RATE,
            0, 0, 0,
            forward_speed, 0, 0,
            0, 0, 0,
            0,
            math.radians(yaw_rate),
        )

    def send_goto_global(self, lat: float, lon: float, alt: float = 0.0) -> None:
        """Kirim target koordinat GPS (derajat) dalam mode GUIDED."""
        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt)):
            raise BoatError(f"Koordinat target tidak valid: ({lat}, {lon}, {alt}).")
        self.poll(check_guided=True)
        # type_mask 3576: pakai posisi (lat_int, lon_int, alt), abaikan kecepatan, akselerasi, yaw, yaw_rate
        self.mav.mav.set_position_target_global_int_send(
            0,
            self.sysid,
            self.compid,
            mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            3576,
            int(round(lat * 1e7)),
            int(round(lon * 1e7)),
            float(alt),
            0, 0, 0,
            0, 0, 0,
            0, 0,
        )

    def safe_stop_and_close(self) -> None:
        """Pindah ke HOLD, disarm (jika dikendalikan program), lalu tutup koneksi."""
        if self._closed or self.mav is None:
            return
        try:
            self.poll(check_guided=False)
            if self._armed_by_program and self.telemetry.armed:
                if self.telemetry.mode != "GUIDED":
                    print(f"Operator memegang kendali (mode {self.telemetry.mode}), kapal dibiarkan.")
                else:
                    print("Menghentikan kapal (HOLD + disarm) ...")
                    try:
                        self.set_mode("HOLD")
                    except BoatError as exc:
                        print(f"HOLD gagal ({exc}), tetap mencoba disarm.")
                    self._send_command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0)
                    self._wait_until(lambda: not self.telemetry.armed, 5.0, "Gagal disarm.")
                    self._armed_by_program = False
                    print("DISARMED")
        except (BoatError, OSError) as exc:
            print(f"PERINGATAN SAAT MENGAMANKAN KAPAL: {exc}. Ambil alih lewat Mission Planner / RC!")
        finally:
            self.close()

    def close(self) -> None:
        if self.mav is not None and not self._closed:
            self.mav.close()
        self._closed = True
