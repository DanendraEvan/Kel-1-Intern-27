from dataclasses import dataclass
import time

import cv2

from src import config


@dataclass(frozen=True)
class PerformanceSnapshot:
    fps: float
    process_ms: float
    width: int
    height: int
    target_fps: float


class PerformanceMonitor:
    def __init__(self, smoothing=0.2):
        if not 0 < smoothing <= 1:
            raise ValueError("smoothing harus lebih besar dari 0 dan maksimal 1.")
        self.smoothing = smoothing
        self._last_frame_started = None
        self._fps = 0.0

    def measure(self, frame_started, frame_shape, frame_finished=None):
        frame_finished = time.perf_counter() if frame_finished is None else frame_finished
        process_ms = max(0.0, (frame_finished - frame_started) * 1000)

        if self._last_frame_started is not None:
            interval = frame_started - self._last_frame_started
            instantaneous_fps = 1.0 / interval if interval > 0 else 0.0
        else:
            instantaneous_fps = 1000.0 / process_ms if process_ms > 0 else 0.0

        if self._fps == 0.0:
            self._fps = instantaneous_fps
        else:
            self._fps += self.smoothing * (instantaneous_fps - self._fps)
        self._last_frame_started = frame_started

        height, width = frame_shape[:2]
        return PerformanceSnapshot(
            fps=self._fps,
            process_ms=process_ms,
            width=width,
            height=height,
            target_fps=config.TARGET_FPS,
        )

    @staticmethod
    def draw(frame, snapshot):
        if frame.ndim == 2:
            display = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            display = frame

        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (display.shape[1], 52), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, display, 0.35, 0, display)

        first_line = (
            f"FPS {snapshot.fps:.1f} / cap {snapshot.target_fps:g}"
            f"   |   Proses {snapshot.process_ms:.1f} ms"
        )
        second_line = f"Frame {snapshot.width}x{snapshot.height}"
        cv2.putText(display, first_line, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(display, second_line, (10, 44), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (210, 230, 255), 1, cv2.LINE_AA)
        return display
