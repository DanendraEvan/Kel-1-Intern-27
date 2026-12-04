from dataclasses import dataclass
import math
import threading
from pathlib import Path
import time

import cv2

from src import config
from src.kamera import (
    is_live_source,
    open_camera,
    prepare_frame,
    wait_for_next_frame,
)
from src.performa import PerformanceMonitor


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    role: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self):
        return max(0, self.x2 - self.x1)

    @property
    def height(self):
        return max(0, self.y2 - self.y1)


class OpenVINODetector:
    def __init__(
        self,
        model_path=config.MODEL_PATH,
        confidence=config.CONFIDENCE,
        image_size=config.IMAGE_SIZE,
        device=config.OPENVINO_DEVICE,
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model OpenVINO tidak ditemukan: {model_path}")
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                label = str(result.names[class_id])
                coordinates = box.xyxy[0].cpu().tolist()
                x1, y1, x2, y2 = (int(round(value)) for value in coordinates)
                detections.append(
                    Detection(
                        class_id=class_id,
                        label=label,
                        role=config.CLASS_TO_ROLE.get(label.lower(), "unknown"),
                        confidence=float(box.conf[0].item()),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )
        return detections


def warmup_detector(capture, detector, seconds=None, source=None, print_fn=print):
    """Run inference before preview; rewind file inputs after the warm-up."""
    seconds = config.WARMUP_SECONDS if seconds is None else seconds
    if seconds < 0:
        raise ValueError("Durasi warm-up tidak boleh negatif.")
    if seconds == 0:
        print_fn("Warm-up dilewati (BUOY_WARMUP_SECONDS=0).")
        return

    live_source = is_live_source(source)
    start_position = None
    if not live_source:
        start_position = capture.get(cv2.CAP_PROP_POS_FRAMES)

    stop_countdown = threading.Event()

    def show_countdown():
        print_fn(f"Warm-up OpenVINO dimulai: {seconds} detik.")
        for remaining in range(math.ceil(seconds), 0, -1):
            if stop_countdown.is_set():
                return
            print_fn(f"Persiapan video: {remaining} detik lagi...")
            if stop_countdown.wait(1):
                return
        print_fn("Persiapan video: 0 detik lagi...")

    countdown = threading.Thread(target=show_countdown, daemon=True)
    countdown.start()
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                if live_source:
                    raise RuntimeError("Gagal membaca frame webcam selama warm-up.")
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_position):
                    raise RuntimeError(
                        "Video mencapai akhir dan tidak dapat diulang saat warm-up."
                    )
                continue
            detector.detect(prepare_frame(frame))
    finally:
        stop_countdown.set()
        countdown.join()
        if not live_source and not capture.set(cv2.CAP_PROP_POS_FRAMES, start_position):
            raise RuntimeError("Gagal mengembalikan posisi video setelah warm-up.")

    print_fn("Warm-up selesai. Preview dimulai.")


def draw_detections(frame, detections):
    for detection in detections:
        color = (0, 180, 255)
        if detection.role in ("blue_buoy", "blue_box"):
            color = (255, 120, 0)
        elif detection.role == "yellow_square":
            color = (0, 220, 255)
        elif detection.role == "green_buoy":
            color = (0, 220, 0)
        elif detection.role == "red_buoy":
            color = (0, 0, 255)

        cv2.rectangle(frame, (detection.x1, detection.y1), (detection.x2, detection.y2), color, 2)
        text = f"{detection.label}/{detection.role} {detection.confidence:.2f}"
        cv2.putText(frame, text, (detection.x1, max(20, detection.y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def main():
    detector = OpenVINODetector()
    capture = open_camera()
    performance = PerformanceMonitor()
    try:
        warmup_detector(capture, detector)
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            frame = prepare_frame(frame)
            detections = detector.detect(frame)
            draw_detections(frame, detections)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow("Deteksi OpenVINO", performance.draw(frame, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
