from src import config
from src.detection import Detection, OpenVINODetector, draw_detections, warmup_detector
from src.kamera import open_camera, prepare_frame, wait_for_next_frame
from src.performa import PerformanceMonitor
import cv2
import time


def estimate_distance_m(pixel_width, real_width_m, focal_length_px):
    if pixel_width <= 0 or real_width_m is None or focal_length_px is None:
        return None
    if real_width_m <= 0 or focal_length_px <= 0:
        raise ValueError("Ukuran buoy dan focal length harus bernilai positif.")
    return (real_width_m * focal_length_px) / pixel_width


def calibrate_focal_length_px(pixel_width, real_width_m, known_distance_m):
    if pixel_width <= 0 or real_width_m <= 0 or known_distance_m <= 0:
        raise ValueError("Lebar piksel, lebar nyata, dan jarak harus bernilai positif.")
    return (pixel_width * known_distance_m) / real_width_m


def estimate_detection_distance(detection: Detection):
    if detection.role not in ("blue_buoy", "green_buoy", "red_buoy"):
        return None
    return estimate_distance_m(
        detection.width,
        config.KNOWN_BUOY_WIDTH_M,
        config.CAMERA_FX_PX,
    )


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
            for detection in detections:
                distance = estimate_detection_distance(detection)
                text = "jarak: kalibrasi belum diatur"
                if distance is not None:
                    text = f"jarak ~{distance:.2f} m"
                cv2.putText(frame, text, (detection.x1, detection.y2 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            stats = performance.measure(frame_started, frame.shape)
            cv2.imshow("Estimasi Jarak Buoy", performance.draw(frame, stats))
            if wait_for_next_frame(frame_started) == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
