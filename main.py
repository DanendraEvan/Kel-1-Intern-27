"""Program utama Final Projek: Autonomous Gate Navigation (Webcam + YOLO + Mission Planner)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

import config
from boat_controller import BoatController, BoatError, BoatTelemetry
from detector import DetectorError, YoloGateDetector
from navigator import Detection, GateNavigator, NavCommand

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_CYAN = (255, 255, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)


def parse_source(raw: str) -> int | str:
    """Konversi '0', '1', dst. ke int untuk webcam, atau biarkan string untuk file/stream."""
    return int(raw) if raw.isdigit() else raw


def resolve_model_path(raw: str) -> Path:
    """Cari path model relatif ke CWD, lalu fallback ke direktori Final Projek."""
    path = Path(raw)
    if path.exists() or path.is_absolute():
        return path
    return Path(__file__).resolve().parent / path


def draw_hud(
    frame,
    detections: list[Detection],
    cmd: NavCommand,
    telemetry: BoatTelemetry,
    fps: float,
    paused: bool,
    dry_run: bool,
) -> None:
    """Gambar bounding box, garis gate, target tengah, dan panel telemetri pada frame."""
    height, width = frame.shape[:2]
    frame_cx = width // 2

    # Garis referensi tengah haluan kamera
    cv2.line(frame, (frame_cx, 0), (frame_cx, height), (120, 120, 120), 1)

    # Semua deteksi YOLO
    for det in detections:
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        color = COLOR_YELLOW
        if cmd.left_post is det:
            color = COLOR_RED
        elif cmd.right_post is det:
            color = COLOR_GREEN

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{det.label} {det.confidence:.2f}",
            (x1, max(20, y1 - 8)),
            FONT,
            0.55,
            color,
            2,
        )

    # Garis penghubung gate & titik tengah target
    if cmd.left_post is not None and cmd.right_post is not None:
        lx, ly = int(cmd.left_post.cx), int(cmd.left_post.cy)
        rx, ry = int(cmd.right_post.cx), int(cmd.right_post.cy)
        cv2.line(frame, (lx, ly), (rx, ry), COLOR_CYAN, 2)

    if cmd.gate_center is not None:
        gx, gy = int(cmd.gate_center[0]), int(cmd.gate_center[1])
        cv2.circle(frame, (gx, gy), 8, COLOR_CYAN, -1)
        cv2.line(frame, (frame_cx, gy), (gx, gy), COLOR_YELLOW, 2)

    # Panel status kiri atas
    mode_txt = "DRY-RUN" if dry_run else f"{telemetry.mode} ({'ARMED' if telemetry.armed else 'DISARM'})"
    state_txt = "PAUSED" if paused else cmd.state
    spd_cmd = 0.0 if paused else cmd.forward_speed
    yaw_cmd = 0.0 if paused else cmd.yaw_rate

    lines = [
        f"State : {state_txt}  |  FPS: {fps:.1f}",
        f"Link  : {mode_txt}  |  Hdg: {telemetry.heading} deg  Spd: {telemetry.groundspeed:.1f} m/s",
        f"Cmd   : maju={spd_cmd:+.2f} m/s  belok={yaw_cmd:+.1f} deg/s",
        "Keys  : [SPACE] Pause/Resume  |  [Q] Stop & Keluar",
    ]
    cv2.rectangle(frame, (8, 8), (min(width - 8, 560), 112), COLOR_BLACK, -1)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (16, 30 + i * 24), FONT, 0.55, COLOR_WHITE, 1, cv2.LINE_AA)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous Boat Gate Navigation (Webcam + YOLO + Mission Planner SITL)"
    )
    parser.add_argument("--model", default=config.MODEL_PATH, help="Path model YOLO (.pt atau folder OpenVINO)")
    parser.add_argument("--source", default=str(config.CAMERA_SOURCE), help="Sumber kamera (0 = webcam) atau file video")
    parser.add_argument("--port", default=config.ALAMAT, help="Alamat MAVLink (mis. tcp:127.0.0.1:5762 atau COM5)")
    parser.add_argument("--baud", type=int, default=config.BAUD, help="Baud rate jika memakai port serial")
    parser.add_argument("--conf", type=float, default=config.CONF_THRESHOLD, help="Confidence threshold YOLO")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=config.DRY_RUN,
        help="Jalankan deteksi webcam + navigasi tanpa menyambung ke Mission Planner / Pixhawk",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    source = parse_source(args.source)

    try:
        detector = YoloGateDetector(resolve_model_path(args.model), conf=args.conf, imgsz=config.INFER_IMGSZ)
    except DetectorError as exc:
        print(f"GAGAL: {exc}")
        return 1

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"GAGAL: Kamera/sumber '{source}' tidak bisa dibuka.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    navigator = GateNavigator()
    boat: BoatController | None = None

    exit_code = 0
    paused = False
    control_period = 1.0 / max(config.CONTROL_HZ, 1.0)
    last_send = 0.0
    last_time = time.monotonic()

    try:
        if not args.dry_run:
            boat = BoatController(alamat=args.port, baud=args.baud)
            boat.connect()
            boat.prepare_guided_arm()
        else:
            print("Mode DRY-RUN aktif (tanpa koneksi Mission Planner / Pixhawk).")

        print("Loop autonomous berjalan. Tekan [Q] di jendela kamera atau Ctrl+C untuk berhenti.")

        while True:
            ok, frame = cap.read()
            if not ok:
                if isinstance(source, str):
                    # Jika sumber berupa file video uji, putar ulang dari awal
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("GAGAL: Frame webcam tidak terbaca.")
                exit_code = 1
                break

            now = time.monotonic()
            dt = max(now - last_time, 1e-3)
            last_time = now
            fps = 1.0 / dt

            detections = detector.detect(frame)
            height, width = frame.shape[:2]

            if paused:
                cmd = NavCommand(forward_speed=0.0, yaw_rate=0.0, state="PAUSED")
            else:
                cmd = navigator.update(detections, width, height, now=now, dt=dt)

            if boat is not None:
                telemetry = boat.poll(check_guided=True)
                if now - last_send >= control_period:
                    if paused:
                        boat.send_velocity(0.0, 0.0)
                    else:
                        boat.send_velocity(cmd.forward_speed, cmd.yaw_rate)
                    last_send = now
            else:
                telemetry = BoatTelemetry(mode="DRY-RUN", armed=not paused)

            draw_hud(frame, detections, cmd, telemetry, fps=fps, paused=paused, dry_run=args.dry_run)
            cv2.imshow("Autonomous Boat - Gate Navigation", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q atau ESC
                break
            if key == ord(" "):
                paused = not paused
                if not paused:
                    navigator.reset()
                print("Status:", "PAUSED" if paused else "RESUMED")

    except KeyboardInterrupt:
        print("\nDihentikan dengan Ctrl+C.")
        exit_code = 130
    except (BoatError, OSError) as exc:
        print(f"GAGAL: {exc}")
        exit_code = 1
    finally:
        if boat is not None:
            boat.safe_stop_and_close()
        cap.release()
        cv2.destroyAllWindows()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
