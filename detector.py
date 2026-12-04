"""Wrapper deteksi objek berbasis YOLO (Ultralytics .pt maupun OpenVINO)."""

from __future__ import annotations

from pathlib import Path

from navigator import Detection


class DetectorError(Exception):
    """Kesalahan saat memuat atau menjalankan model deteksi YOLO."""


class YoloGateDetector:
    """Detektor objek YOLO untuk file `.pt` maupun folder model OpenVINO."""

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.35,
        imgsz: int | tuple[int, int] = 640,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf = conf
        self.imgsz = imgsz

        if not self.model_path.exists():
            raise DetectorError(
                f"Model YOLO tidak ditemukan di '{self.model_path}'. "
                "Letakkan file best.pt atau folder OpenVINO hasil training Day 4 ke folder models/, "
                "atau arahkan dengan argumen --model."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorError(
                "Library 'ultralytics' belum terpasang. Jalankan: pip install ultralytics"
            ) from exc

        try:
            self._model = YOLO(str(self.model_path), task="detect")
        except Exception as exc:
            raise DetectorError(f"Gagal memuat model '{self.model_path}': {exc}") from exc

    def detect(self, frame) -> list[Detection]:
        """Jalankan inferensi pada 1 frame BGR OpenCV dan kembalikan daftar Detection."""
        results = self._model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = result.names or getattr(self._model, "names", {}) or {}
        detections: list[Detection] = []

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for (x1, y1, x2, y2), score, cls_idx in zip(xyxy_list, conf_list, cls_list):
            idx = int(cls_idx)
            if isinstance(names, dict):
                label = str(names.get(idx, idx))
            elif isinstance(names, (list, tuple)) and 0 <= idx < len(names):
                label = str(names[idx])
            else:
                label = str(idx)

            detections.append(
                Detection(
                    label=label,
                    confidence=float(score),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )

        return detections
