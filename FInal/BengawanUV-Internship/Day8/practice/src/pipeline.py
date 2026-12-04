import time
from datetime import datetime

import cv2

from src import config
from src.detection import OpenVINODetector, draw_detections, warmup_detector
from src.jarak_buoy import estimate_detection_distance
from src.kamera import open_camera, prepare_frame, wait_for_next_frame
from src.keputusan import MissionState, evaluate_mission
from src.kontur import draw_contours, find_contours
from src.mask import clean_mask
from src.performa import PerformanceMonitor
from src.roi import draw_roi


def save_photo(frame):
    config.CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    filename = config.CAPTURE_DIR / f"yellow_square_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(filename), frame):
        raise RuntimeError(f"Gagal menyimpan foto target: {filename}")
    return filename


def annotate_distances(frame, detections):
    for detection in detections:
        if detection.role not in ("blue_buoy", "green_buoy", "red_buoy"):
            continue
        distance = estimate_detection_distance(detection)
        if distance is None:
            text = "jarak: atur kalibrasi"
        else:
            text = f"~{distance:.2f} m"
        cv2.putText(
            frame,
            text,
            (detection.x1, min(frame.shape[0] - 8, detection.y2 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )


def main():
    detector = OpenVINODetector()
    capture = open_camera()
    state = MissionState()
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
            yellow_mask = clean_mask(frame, "yellow")
            blue_mask = clean_mask(frame, "blue")
            yellow_contours = find_contours(yellow_mask)
            blue_contours = find_contours(blue_mask)
            decision = evaluate_mission(
                detections,
                frame.shape,
                state,
                yellow_contours=yellow_contours,
            )

            if decision.capture_photo:
                saved_path = save_photo(frame)
                state.photo_captured = True
                print(f"Foto kotak kuning tersimpan: {saved_path}")
            if decision.mission_complete:
                state.finished = True

            display = draw_roi(frame.copy())
            draw_detections(display, detections)
            draw_contours(display, blue_contours, color=(255, 100, 0))
            draw_contours(display, yellow_contours, color=(0, 220, 255))
            annotate_distances(display, detections)

            stats = performance.measure(frame_started, display.shape)

            color = (0, 220, 0)
            if decision.action.startswith("HINDARI"):
                color = (0, 100, 255)
            elif decision.action == "FINISH":
                color = (255, 150, 0)
            cv2.putText(display, f"Aksi: {decision.action}", (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.putText(display, decision.reason, (18, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.putText(display, f"Foto: {'OK' if state.photo_captured else 'belum'}",
                        (18, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.imshow(config.WINDOW_NAME, performance.draw(display, stats))
            if config.SHOW_DEBUG_MASKS:
                cv2.imshow("Mask kuning", yellow_mask)
                cv2.imshow("Mask biru", blue_mask)
            if wait_for_next_frame(frame_started) == ord("q"):
                break
            if state.finished:
                print("Misi selesai.")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
