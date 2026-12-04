import cv2
import numpy as np
import sys
import time

from src import config
from src.hsv import threshold_color
from src.kamera import open_camera, prepare_frame, wait_for_next_frame
from src.performa import PerformanceMonitor


def clean_mask(frame, color):
    mask = threshold_color(frame, color)
    size = config.MASK_KERNEL_SIZE
    kernel = np.ones((size, size), dtype=np.uint8)
    iterations = config.MASK_MORPH_ITERATIONS
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def main():
    color = sys.argv[1].lower() if len(sys.argv) > 1 else "blue"
    if color not in config.HSV_RANGES:
        raise ValueError(f"Warna harus salah satu dari: {', '.join(config.HSV_RANGES)}")
    capture = open_camera()
    performance = PerformanceMonitor()
    try:
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            frame = prepare_frame(frame)
            mask = clean_mask(frame, color)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow(f"Mask {color}", performance.draw(mask, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
