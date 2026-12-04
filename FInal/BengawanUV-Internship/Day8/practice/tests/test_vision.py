import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.detection import Detection, warmup_detector
from src.jarak_buoy import calibrate_focal_length_px, estimate_distance_m
from src.keputusan import MissionState, evaluate_mission
from src.kontur import ContourCandidate, contour_overlaps_box, find_contours
from src.kamera import is_live_source, prepare_frame
from src.mask import clean_mask
from src.performa import PerformanceMonitor
from src.roi import point_in_roi
from src.simulasi_misi import VisionMissionController

class VisionTests(unittest.TestCase):
    def test_warmup_processes_and_rewinds_video_source(self):
        class FakeCapture:
            def __init__(self):
                self.position = 7
                self.frames_read = 0

            def get(self, _property):
                return self.position

            def set(self, _property, value):
                self.position = value
                return True

            def read(self):
                self.frames_read += 1
                self.position += 1
                return True, np.zeros((32, 48, 3), dtype=np.uint8)

        class FakeDetector:
            def __init__(self):
                self.frames = []

            def detect(self, frame):
                self.frames.append(frame)

        capture = FakeCapture()
        detector = FakeDetector()
        messages = []
        with patch("src.detection.time.monotonic", side_effect=[0.0, 0.0, 0.02]):
            warmup_detector(
                capture,
                detector,
                seconds=0.01,
                source="/home/dimitri/kuliah/MAGANG BUV/Copy of dataset.mp4",
                print_fn=messages.append,
            )

        self.assertEqual(len(detector.frames), 1)
        self.assertEqual(detector.frames[0].shape, (640, 640, 3))
        self.assertEqual(capture.position, 7)
        self.assertIn("Warm-up selesai. Preview dimulai.", messages)

    def test_warmup_can_be_disabled(self):
        class UnusedCapture:
            def read(self):
                raise AssertionError("disabled warm-up must not read frames")

        class UnusedDetector:
            def detect(self, _frame):
                raise AssertionError("disabled warm-up must not run inference")

        warmup_detector(UnusedCapture(), UnusedDetector(), seconds=0, print_fn=lambda _: None)

    def test_live_source_detection_handles_camera_indices_and_video_paths(self):
        self.assertTrue(is_live_source(0))
        self.assertTrue(is_live_source("0"))
        self.assertFalse(is_live_source("1203.mp4"))

    def test_simulation_uses_detection_to_pass_gate_and_avoid_box_right(self):
        controller = VisionMissionController()
        gate_detections = [
            Detection(1, "bg", "green_buoy", 0.9, 150, 280, 210, 390),
            Detection(2, "br", "red_buoy", 0.9, 430, 280, 490, 390),
        ]
        guidance = controller.update(gate_detections, (640, 640, 3))
        self.assertEqual(guidance.action, "SEJAJARKAN DI TENGAH GATE")
        self.assertEqual(guidance.steering, 0.0)

        crossed_gate = [
            Detection(1, "bg", "green_buoy", 0.9, 150, 470, 210, 630),
            Detection(2, "br", "red_buoy", 0.9, 430, 470, 490, 630),
        ]
        next_gate = [
            Detection(1, "bg", "green_buoy", 0.9, 150, 200, 210, 350),
            Detection(2, "br", "red_buoy", 0.9, 430, 200, 490, 350),
        ]
        for expected_gate_count in (1, 2, 3):
            controller.update(crossed_gate, (640, 640, 3))
            self.assertEqual(controller.gates_passed, expected_gate_count)
            if expected_gate_count < 3:
                controller.update([], (640, 640, 3))
                controller.update(crossed_gate, (640, 640, 3))
                self.assertEqual(controller.gates_passed, expected_gate_count)
                controller.update(next_gate, (640, 640, 3))
        self.assertTrue(controller.phase.startswith("STAGE 2"))

        box = Detection(3, "sb", "blue_box", 0.95, 270, 250, 370, 420)
        guidance = controller.update([box], (640, 640, 3))
        self.assertEqual(guidance.action, "HINDARI BOX DARI KANAN")
        self.assertGreater(guidance.steering, 0)

        passed_box = Detection(3, "sb", "blue_box", 0.95, 250, 460, 350, 630)
        guidance = controller.update([passed_box], (640, 640, 3))
        self.assertTrue(controller.phase.startswith("STAGE 3"))

        yellow = Detection(4, "sy", "yellow_square", 0.95, 250, 350, 390, 540)
        guidance = controller.update([yellow], (640, 640, 3))
        self.assertTrue(guidance.capture_photo)
        self.assertTrue(controller.photo_captured)
        self.assertTrue(controller.phase.startswith("STAGE 4"))

        finish_buoys = [
            Detection(0, "bb", "blue_buoy", 0.9, 90, 460, 140, 610),
            Detection(0, "bb", "blue_buoy", 0.9, 295, 460, 345, 610),
            Detection(0, "bb", "blue_buoy", 0.9, 500, 460, 550, 610),
        ]
        guidance = controller.update(finish_buoys, (640, 640, 3))
        self.assertTrue(guidance.mission_complete)
        self.assertTrue(controller.finished)

    def test_performance_monitor_reports_fps_latency_and_resolution(self):
        monitor = PerformanceMonitor(smoothing=1.0)
        first = monitor.measure(1.0, (640, 640, 3), frame_finished=1.04)
        second = monitor.measure(1.04, (640, 640, 3), frame_finished=1.08)

        self.assertAlmostEqual(first.process_ms, 40.0)
        self.assertAlmostEqual(second.fps, 25.0)
        self.assertEqual((second.width, second.height), (640, 640))
        preview = monitor.draw(np.zeros((640, 640), dtype=np.uint8), second)
        self.assertEqual(preview.shape, (640, 640, 3))

    def test_prepare_frame_fits_square_without_stretching(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (10, 20, 30)
        prepared = prepare_frame(frame)

        self.assertEqual(prepared.shape, (640, 640, 3))
        self.assertTrue(np.all(prepared[:139, 0] == 114))
        self.assertTrue(np.all(prepared[140:500, 100:540] == (10, 20, 30)))

    def test_roi_contains_lower_center_but_not_upper_corner(self):
        shape = (100, 200, 3)
        self.assertTrue(point_in_roi((100, 90), shape))
        self.assertFalse(point_in_roi((2, 2), shape))

    def test_blue_mask_and_contour(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[30:70, 30:70] = (255, 0, 0)
        mask = clean_mask(frame, "blue")
        candidates = find_contours(mask, min_area=20)
        self.assertTrue(candidates)
        self.assertGreaterEqual(candidates[0].area, 20)

    def test_contour_overlap(self):
        candidate = ContourCandidate(20, 20, 30, 30, 900.0)
        self.assertTrue(contour_overlaps_box(candidate, (10, 10, 60, 60)))
        self.assertFalse(contour_overlaps_box(candidate, (70, 70, 90, 90)))

    def test_distance_requires_calibration_and_uses_pinhole_formula(self):
        self.assertIsNone(estimate_distance_m(50, None, 500))
        self.assertAlmostEqual(estimate_distance_m(50, 0.2, 500), 2.0)
        self.assertAlmostEqual(calibrate_focal_length_px(50, 0.2, 2.0), 500)

    def test_far_yellow_target_does_not_trigger_photo(self):
        target = Detection(4, "sy", "yellow_square", 0.9, 80, 40, 120, 80)
        decision = evaluate_mission([target], (720, 1280, 3), MissionState())
        self.assertFalse(decision.capture_photo)

    def test_photo_requires_near_target_and_hsv_confirmation(self):
        target = Detection(4, "sy", "yellow_square", 0.9, 500, 450, 700, 650)
        contour = ContourCandidate(520, 470, 160, 160, 20000.0)
        decision = evaluate_mission(
            [target], (720, 1280, 3), MissionState(), yellow_contours=[contour]
        )
        self.assertTrue(decision.capture_photo)

    def test_blue_box_has_avoidance_priority(self):
        obstacle = Detection(3, "sb", "blue_box", 0.95, 250, 450, 450, 650)
        yellow = Detection(4, "sy", "yellow_square", 0.9, 500, 450, 700, 650)
        decision = evaluate_mission(
            [obstacle, yellow],
            (720, 1280, 3),
            MissionState(),
            yellow_contours=[ContourCandidate(520, 470, 160, 160, 20000.0)],
        )
        self.assertTrue(decision.action.startswith("HINDARI"))
        self.assertFalse(decision.capture_photo)

    def test_blue_buoy_finishes_after_photo(self):
        state = MissionState(photo_captured=True)
        buoy = Detection(0, "bb", "blue_buoy", 0.9, 500, 450, 700, 650)
        decision = evaluate_mission([buoy], (720, 1280, 3), state)
        self.assertTrue(decision.mission_complete)
        self.assertTrue(state.finished)


if __name__ == "__main__":
    unittest.main()
