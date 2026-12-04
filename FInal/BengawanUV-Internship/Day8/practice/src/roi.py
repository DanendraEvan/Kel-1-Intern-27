import time

import cv2
import numpy as np

from src import config
from src.kamera import open_camera, prepare_frame, wait_for_next_frame
from src.performa import PerformanceMonitor


def polygon_pixels(frame_shape, polygon=config.DECISION_ROI):
    height, width = frame_shape[:2]
    return np.array(
        [(round(x * width), round(y * height)) for x, y in polygon],
        dtype=np.int32,
    )


def point_in_roi(point, frame_shape, polygon=config.DECISION_ROI):
    vertices = polygon_pixels(frame_shape, polygon)
    return cv2.pointPolygonTest(vertices, (float(point[0]), float(point[1])), False) >= 0


def crop_roi(frame, polygon=config.DECISION_ROI):
    vertices = polygon_pixels(frame.shape, polygon)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [vertices], 255)
    return cv2.bitwise_and(frame, frame, mask=mask)


def draw_roi(frame, polygon=config.DECISION_ROI):
    vertices = polygon_pixels(frame.shape, polygon)
    cv2.polylines(frame, [vertices], True, (255, 255, 0), 2)
    return frame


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
            frame = draw_roi(frame)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow("ROI", performance.draw(frame, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
