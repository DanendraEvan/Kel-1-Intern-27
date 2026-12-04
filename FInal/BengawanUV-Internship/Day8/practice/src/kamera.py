import math
import time

import cv2
import numpy as np

from src import config
from src.performa import PerformanceMonitor


def is_live_source(source=None):
    source = config.RAW_SOURCE if source is None else source
    return isinstance(source, int) or str(source).isdigit()


def open_camera(source=None):
    source = config.RAW_SOURCE if source is None else source
    if isinstance(source, str) and not source.isdigit():
        from pathlib import Path

        path = Path(source)
        if not path.is_absolute():
            path = config.PROJECT_DIR / path
        source = str(path)
    else:
        source = int(source)

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Tidak dapat membuka sumber video: {source}")
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def prepare_frame(frame):
    """Fit a frame into the configured canvas without changing its aspect ratio."""
    target_width = config.FRAME_WIDTH
    target_height = config.FRAME_HEIGHT
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Ukuran frame harus lebih besar dari nol.")

    height, width = frame.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=interpolation)

    canvas = np.full(
        (target_height, target_width, 3),
        114,
        dtype=frame.dtype,
    )
    x_offset = (target_width - resized_width) // 2
    y_offset = (target_height - resized_height) // 2
    canvas[
        y_offset:y_offset + resized_height,
        x_offset:x_offset + resized_width,
    ] = resized
    return canvas


def wait_for_next_frame(frame_started):
    """Display briefly while capping the loop to the configured maximum FPS."""
    frame_budget = 1.0 / config.TARGET_FPS if config.TARGET_FPS > 0 else 0
    remaining = frame_budget - (time.perf_counter() - frame_started)
    delay_ms = max(1, math.ceil(remaining * 1000))
    return cv2.waitKey(delay_ms) & 0xFF


def main():
    capture = open_camera()
    performance = PerformanceMonitor()
    try:
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            frame = prepare_frame(frame)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow("Kamera Day8", performance.draw(frame, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
