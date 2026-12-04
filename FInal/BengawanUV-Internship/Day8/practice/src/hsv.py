import cv2
import numpy as np
import sys
import time

from src import config
from src.kamera import open_camera, prepare_frame, wait_for_next_frame
from src.performa import PerformanceMonitor


WINDOW_NAME = "HSV - kontrol"


def _ignore(_value):
    return None


def color_bounds(color):
    try:
        lower, upper = config.HSV_RANGES[color]
    except KeyError as error:
        raise ValueError(f"Warna tidak dikenal: {color}") from error
    return np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)


def threshold_color(frame, color):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower, upper = color_bounds(color)
    return cv2.inRange(hsv, lower, upper)


def create_trackbars(color):
    lower, upper = config.HSV_RANGES[color]
    cv2.namedWindow(WINDOW_NAME)
    for name, value, maximum in (
        ("H min", lower[0], 179),
        ("S min", lower[1], 255),
        ("V min", lower[2], 255),
        ("H max", upper[0], 179),
        ("S max", upper[1], 255),
        ("V max", upper[2], 255),
    ):
        cv2.createTrackbar(name, WINDOW_NAME, value, maximum, _ignore)


def read_trackbars():
    lower = []
    upper = []
    for name in ("H", "S", "V"):
        minimum_value = cv2.getTrackbarPos(f"{name} min", WINDOW_NAME)
        maximum_value = cv2.getTrackbarPos(f"{name} max", WINDOW_NAME)
        lower.append(min(minimum_value, maximum_value))
        upper.append(max(minimum_value, maximum_value))
    return np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)


def main():
    color = sys.argv[1].lower() if len(sys.argv) > 1 else "blue"
    if color not in config.HSV_RANGES:
        raise ValueError(f"Warna harus salah satu dari: {', '.join(config.HSV_RANGES)}")
    lower, upper = color_bounds(color)
    capture = open_camera()
    performance = PerformanceMonitor()
    try:
        create_trackbars(color)
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            frame = prepare_frame(frame)
            lower, upper = read_trackbars()
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            cv2.putText(frame, f"HSV: {tuple(lower)} - {tuple(upper)}", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow("HSV - frame", performance.draw(frame, stats))
            cv2.imshow(f"HSV - {color}", performance.draw(mask, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
        print(f"HSV_RANGES['{color}'] = ({tuple(lower)}, {tuple(upper)})")
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
