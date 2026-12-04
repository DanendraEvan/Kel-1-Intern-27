from dataclasses import dataclass
import sys
import time

import cv2

from src import config
from src.kamera import open_camera, prepare_frame, wait_for_next_frame
from src.mask import clean_mask
from src.performa import PerformanceMonitor


@dataclass(frozen=True)
class ContourCandidate:
    x: int
    y: int
    width: int
    height: int
    area: float

    @property
    def center(self):
        return (self.x + self.width // 2, self.y + self.height // 2)


def find_contours(mask, min_area=config.MIN_CONTOUR_AREA):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        candidates.append(ContourCandidate(x, y, width, height, area))
    return sorted(candidates, key=lambda candidate: candidate.area, reverse=True)


def contour_overlaps_box(candidate, box, minimum_overlap=0.15):
    x1, y1, x2, y2 = box
    left = max(candidate.x, x1)
    top = max(candidate.y, y1)
    right = min(candidate.x + candidate.width, x2)
    bottom = min(candidate.y + candidate.height, y2)
    intersection = max(0, right - left) * max(0, bottom - top)
    candidate_area = max(1, candidate.width * candidate.height)
    return intersection / candidate_area >= minimum_overlap


def draw_contours(frame, candidates, color=(255, 255, 0)):
    for candidate in candidates:
        cv2.rectangle(
            frame,
            (candidate.x, candidate.y),
            (candidate.x + candidate.width, candidate.y + candidate.height),
            color,
            1,
        )
    return frame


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
            candidates = find_contours(mask)
            display = draw_contours(frame, candidates)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow("Kontur", performance.draw(display, stats))
            cv2.imshow("Mask", performance.draw(mask, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
