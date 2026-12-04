import time
from dataclasses import dataclass
from datetime import datetime

import cv2

from src import config
from src.detection import (
    Detection,
    OpenVINODetector,
    draw_detections,
    warmup_detector,
)
from src.kamera import is_live_source, open_camera, prepare_frame, wait_for_next_frame
from src.performa import PerformanceMonitor


@dataclass(frozen=True)
class Guidance:
    phase: str
    action: str
    steering: float
    speed: float
    capture_photo: bool = False
    mission_complete: bool = False


GATE_PAIR_MAX_Y_GAP_PX = 105
GATE_CROSSING_Y_RATIO = 0.70
GATE_REARM_GAP_PX = 70
OBSTACLE_CROSSING_Y_RATIO = 0.72
PHOTO_MIN_HEIGHT_PX = 115
PHOTO_NEAR_Y_RATIO = 0.62
FINISH_CROSSING_Y_RATIO = 0.72
FINISH_MIN_BUOYS = 3
STEERING_DEADBAND_PX = 18


def _clamp(value, lower=-1.0, upper=1.0):
    return max(lower, min(upper, value))


class VisionMissionController:
    """Produce simulated steering only from object-detection bounding boxes."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = "STAGE 1 - GATE MERAH/HIJAU"
        self.gates_passed = 0
        self.waiting_for_gate_to_clear = False
        self.last_gate_crossing_y = None
        self.obstacle_seen = False
        self.obstacle_passed = False
        self.photo_captured = False
        self.finished = False
        self.last_steering = 0.0

    @staticmethod
    def _center_x(detection):
        return (detection.x1 + detection.x2) / 2

    @staticmethod
    def _center_y(detection):
        return (detection.y1 + detection.y2) / 2

    def _gate_pair(self, detections):
        greens = [d for d in detections if d.role == "green_buoy"]
        reds = [d for d in detections if d.role == "red_buoy"]
        pairs = []
        for green in greens:
            for red in reds:
                vertical_gap = abs(self._center_y(green) - self._center_y(red))
                if vertical_gap <= GATE_PAIR_MAX_Y_GAP_PX:
                    pairs.append((max(self._center_y(green), self._center_y(red)), green, red))
        return max(pairs, key=lambda pair: pair[0]) if pairs else None

    def _align(self, target_x, frame_width):
        error = target_x - frame_width / 2
        if abs(error) <= STEERING_DEADBAND_PX:
            return 0.0
        return _clamp(error / (frame_width * 0.28))

    def update(self, detections, frame_shape):
        frame_height, frame_width = frame_shape[:2]
        if self.finished:
            return Guidance(self.phase, "SELESAI", 0.0, 0.0, mission_complete=True)

        if self.phase.startswith("STAGE 1"):
            pair = self._gate_pair(detections)
            if pair is None:
                self.last_steering *= 0.75
                return Guidance(self.phase, "CARI PASANGAN BUOY", self.last_steering, 0.55)

            pair_center_y, green, red = pair
            if (
                self.waiting_for_gate_to_clear
                and self.last_gate_crossing_y is not None
                and pair_center_y < self.last_gate_crossing_y - GATE_REARM_GAP_PX
            ):
                self.waiting_for_gate_to_clear = False
                self.last_gate_crossing_y = None

            midpoint_x = (self._center_x(green) + self._center_x(red)) / 2
            steering = self._align(midpoint_x, frame_width)
            self.last_steering = steering
            passed_line = min(green.y2, red.y2) >= frame_height * GATE_CROSSING_Y_RATIO
            if passed_line and not self.waiting_for_gate_to_clear:
                self.gates_passed += 1
                self.waiting_for_gate_to_clear = True
                self.last_gate_crossing_y = pair_center_y
                if self.gates_passed >= 3:
                    self.phase = "STAGE 2 - HINDARI BOX BIRU"
                action = f"GATE {self.gates_passed}/3 TERLEWATI"
            else:
                action = "SEJAJARKAN DI TENGAH GATE"
            return Guidance(self.phase, action, steering, 0.55)

        if self.phase.startswith("STAGE 2"):
            boxes = [d for d in detections if d.role == "blue_box"]
            if not boxes:
                if self.obstacle_seen and self.obstacle_passed:
                    self.phase = "STAGE 3 - FOTO KOTAK KUNING"
                    return Guidance(self.phase, "BOX TERLEWATI - LANJUT", 0.0, 0.5)
                self.last_steering *= 0.8
                return Guidance(self.phase, "CARI BOX BIRU", self.last_steering, 0.35)

            box = max(boxes, key=lambda d: d.width * d.height)
            self.obstacle_seen = True
            if self._center_y(box) >= frame_height * OBSTACLE_CROSSING_Y_RATIO:
                self.obstacle_passed = True
                self.phase = "STAGE 3 - FOTO KOTAK KUNING"
                return Guidance(self.phase, "BOX TERLEWATI - LANJUT", 0.0, 0.5)

            # Move the detected box toward image-left to pass it on vessel-right.
            desired_box_x = frame_width * 0.30
            error = self._center_x(box) - desired_box_x
            steering = _clamp(error / (frame_width * 0.24), 0.22, 1.0)
            self.last_steering = steering
            return Guidance(self.phase, "HINDARI BOX DARI KANAN", steering, 0.4)

        if self.phase.startswith("STAGE 3"):
            targets = [d for d in detections if d.role == "yellow_square"]
            if not targets:
                self.last_steering *= 0.8
                return Guidance(self.phase, "CARI KOTAK KUNING", self.last_steering, 0.45)

            target = max(targets, key=lambda d: d.height)
            steering = self._align(self._center_x(target), frame_width)
            self.last_steering = steering
            close_enough = (
                target.height >= PHOTO_MIN_HEIGHT_PX
                and target.y2 >= frame_height * PHOTO_NEAR_Y_RATIO
            )
            if close_enough:
                self.photo_captured = True
                self.phase = "STAGE 4 - FINISH BUOY BIRU"
                return Guidance(
                    self.phase,
                    "FOTO KOTAK KUNING",
                    steering,
                    0.0,
                    capture_photo=True,
                )
            return Guidance(self.phase, "DEKATI KOTAK UNTUK FOTO", steering, 0.4)

        if self.phase.startswith("STAGE 4"):
            if not self.photo_captured:
                return Guidance(self.phase, "FOTO BELUM SELESAI", 0.0, 0.0)
            buoys = [d for d in detections if d.role == "blue_buoy"]
            if len(buoys) < FINISH_MIN_BUOYS:
                self.last_steering *= 0.8
                return Guidance(self.phase, "CARI GATE 3 BUOY BIRU", self.last_steering, 0.45)

            gate_center_x = sum(self._center_x(d) for d in buoys) / len(buoys)
            steering = self._align(gate_center_x, frame_width)
            self.last_steering = steering
            gate_near = min(d.y2 for d in buoys) >= frame_height * FINISH_CROSSING_Y_RATIO
            if gate_near:
                self.finished = True
                self.phase = "MISI SELESAI"
                return Guidance(
                    self.phase,
                    "FINISH GATE TERLEWATI",
                    0.0,
                    0.0,
                    mission_complete=True,
                )
            return Guidance(self.phase, "SEJAJARKAN KE GATE FINISH", steering, 0.45)

        return Guidance(self.phase, "STOP", 0.0, 0.0)


def draw_simulation_status(frame, guidance, controller):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 104), (25, 30, 35), -1)
    cv2.putText(frame, f"SIMULASI DETEKSI | {guidance.phase}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, guidance.action, (10, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 230, 255), 1)
    cv2.putText(frame,
                f"Steer simulasi: {guidance.steering:+.2f} | throttle: {guidance.speed:.2f}"
                f" | Gate: {controller.gates_passed}/3 | Foto: {'OK' if controller.photo_captured else 'belum'}",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1)
    cv2.putText(frame, "Video input hanya untuk visualisasi; command tidak menggerakkan kapal/video.",
                (10, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1)

    center = (frame.shape[1] - 48, frame.shape[0] - 52)
    cv2.circle(frame, center, 32, (240, 240, 240), 2)
    cv2.line(frame, (center[0] - 20, center[1]), (center[0] + 20, center[1]),
             (110, 110, 110), 1)
    arrow_end = (center[0] + round(guidance.steering * 26), center[1] - 18)
    cv2.arrowedLine(frame, center, arrow_end, (0, 220, 255), 3, tipLength=0.35)
    return frame


def save_simulation_photo(frame):
    folder = config.CAPTURE_DIR / "simulation"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"yellow_target_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Gagal menyimpan foto simulasi: {path}")
    return path


def main():
    detector = OpenVINODetector()
    capture = open_camera()
    controller = VisionMissionController()
    performance = PerformanceMonitor()

    try:
        warmup_detector(capture, detector)
        paused = False
        while True:
            if paused:
                key = cv2.waitKey(50) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key == ord("r"):
                    controller.reset()
                    if not is_live_source():
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                elif key == ord("q"):
                    break
                continue

            frame_started = time.perf_counter()
            ok, raw_frame = capture.read()
            if not ok:
                break
            frame = prepare_frame(raw_frame)
            detections = detector.detect(frame)
            guidance = controller.update(detections, frame.shape)
            if guidance.capture_photo:
                photo_path = save_simulation_photo(frame)
                print(f"Foto target simulasi tersimpan: {photo_path}")

            display = frame.copy()
            draw_detections(display, detections)
            draw_simulation_status(display, guidance, controller)
            stats = performance.measure(frame_started, display.shape)
            cv2.imshow("Simulasi Object Detection Day8", performance.draw(display, stats))

            key = wait_for_next_frame(frame_started)
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = True
            elif key == ord("r"):
                controller.reset()
                if not is_live_source():
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if guidance.mission_complete:
                print("Semua tahap misi selesai berdasarkan output object detection.")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
