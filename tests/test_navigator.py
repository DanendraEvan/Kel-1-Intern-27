"""Unit test untuk logika navigasi gate, detektor error handling, dan pengaman boat controller."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from boat_controller import BoatError, cek_batas, is_serial_port  # noqa: E402
from detector import DetectorError, YoloGateDetector  # noqa: E402
from navigator import Detection, GateNavigator  # noqa: E402


def make_box(label: str, cx: float, cy: float = 240.0, size: float = 40.0, conf: float = 0.9) -> Detection:
    half = size / 2.0
    return Detection(
        label=label,
        confidence=conf,
        x1=cx - half,
        y1=cy - half,
        x2=cx + half,
        y2=cy + half,
    )


def test_gate_centered_goes_straight_at_cruise_speed():
    nav = GateNavigator()
    left = make_box("red_buoy", 200.0)
    right = make_box("green_buoy", 440.0)  # tengah = 320 pada lebar 640
    cmd = nav.update([left, right], frame_width=640, frame_height=480, now=1.0, dt=0.1)

    assert cmd.state == "GATE_LOCKED"
    assert cmd.yaw_rate == pytest.approx(0.0)
    assert cmd.forward_speed == pytest.approx(config.CRUISE_SPEED)
    assert cmd.gate_center == pytest.approx((320.0, 240.0))


def test_gate_shifted_right_steers_right_and_left_steers_left():
    nav_right = GateNavigator()
    cmd_r = nav_right.update(
        [make_box("red_buoy", 360.0), make_box("green_buoy", 560.0)],
        frame_width=640,
        frame_height=480,
        now=1.0,
        dt=0.1,
    )
    assert cmd_r.state == "GATE_LOCKED"
    assert cmd_r.yaw_rate > 0.0

    nav_left = GateNavigator()
    cmd_l = nav_left.update(
        [make_box("red_buoy", 80.0), make_box("green_buoy", 240.0)],
        frame_width=640,
        frame_height=480,
        now=1.0,
        dt=0.1,
    )
    assert cmd_l.state == "GATE_LOCKED"
    assert cmd_l.yaw_rate < 0.0


def test_generic_or_custom_single_class_pairs_left_and_right():
    nav = GateNavigator()
    d1 = make_box("tiang_custom", 420.0)
    d2 = make_box("tiang_custom", 220.0)
    cmd = nav.update([d1, d2], frame_width=640, frame_height=480, now=1.0, dt=0.1)

    assert cmd.state == "GATE_LOCKED"
    assert cmd.left_post is d2
    assert cmd.right_post is d1
    assert cmd.yaw_rate == pytest.approx(0.0)


def test_single_post_avoids_collision():
    nav = GateNavigator()
    cmd_left = nav.update([make_box("red_buoy", 200.0)], 640, 480, now=1.0, dt=0.1)
    assert cmd_left.state == "SINGLE_LEFT"
    assert cmd_left.yaw_rate > 0.0

    nav.reset()
    cmd_right = nav.update([make_box("green_buoy", 450.0)], 640, 480, now=1.0, dt=0.1)
    assert cmd_right.state == "SINGLE_RIGHT"
    assert cmd_right.yaw_rate < 0.0


def test_wide_gate_triggers_passing_state():
    nav = GateNavigator()
    # Lebar gate = 440 / 640 = 0.6875 (>= PASS_WIDTH_RATIO 0.55) dan dekat tengah
    cmd = nav.update(
        [make_box("red_buoy", 100.0), make_box("green_buoy", 540.0)],
        frame_width=640,
        frame_height=480,
        now=10.0,
        dt=0.1,
    )
    assert cmd.state == "PASSING_GATE"
    assert cmd.yaw_rate == pytest.approx(0.0)
    assert cmd.forward_speed == pytest.approx(config.PASS_SPEED)

    # Frame berikutnya saat tiang keluar kamera, kapal tetap melintas lurus sampai durasi habis
    cmd_next = nav.update([], frame_width=640, frame_height=480, now=11.0, dt=0.1)
    assert cmd_next.state == "PASSING_GATE"


def test_coasting_then_search_when_lost():
    nav = GateNavigator()
    nav.update([make_box("red_buoy", 200.0), make_box("green_buoy", 440.0)], 640, 480, now=1.0, dt=0.1)

    cmd_coast = nav.update([], 640, 480, now=1.1, dt=0.1)
    assert cmd_coast.state == "COASTING"

    cmd_search = nav.update([], 640, 480, now=1.0 + config.LOST_COAST_SECONDS + 0.2, dt=0.1)
    assert cmd_search.state == "SEARCH"


def test_safety_limits_and_port_detection():
    cek_batas(1.0, 20.0)

    with pytest.raises(BoatError):
        cek_batas(config.BATAS_KECEPATAN + 0.5, 0.0)
    with pytest.raises(BoatError):
        cek_batas(0.0, config.BATAS_BELOK + 5.0)
    with pytest.raises(BoatError):
        cek_batas(math.nan, 0.0)

    assert is_serial_port("COM5") is True
    assert is_serial_port("/dev/ttyACM0") is True
    assert is_serial_port("tcp:127.0.0.1:5762") is False


def test_detector_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(DetectorError, match="Model YOLO tidak ditemukan"):
        YoloGateDetector(tmp_path / "tidak_ada.pt")
