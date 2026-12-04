from dataclasses import dataclass

from src import config
from src.detection import Detection
from src.kontur import ContourCandidate, contour_overlaps_box
from src.roi import point_in_roi


@dataclass
class MissionState:
    photo_captured: bool = False
    finished: bool = False


@dataclass(frozen=True)
class MissionDecision:
    action: str
    reason: str
    capture_photo: bool = False
    mission_complete: bool = False


def evaluate_mission(detections, frame_shape, state, yellow_contours=()):
    if state.finished:
        return MissionDecision("SELESAI", "Misi sudah selesai.", mission_complete=True)

    height, width = frame_shape[:2]
    in_roi = [
        detection for detection in detections
        if point_in_roi(detection.center, frame_shape)
    ]

    obstacles = [
        detection for detection in in_roi
        if detection.role == "blue_box"
    ]
    if obstacles:
        obstacle = max(obstacles, key=lambda detection: detection.width * detection.height)
        center_x = obstacle.center[0]
        if center_x < width * 0.45:
            direction = "KANAN"
        elif center_x > width * 0.55:
            direction = "KIRI"
        else:
            direction = "KIRI" if center_x >= width / 2 else "KANAN"
        return MissionDecision(
            f"HINDARI KE {direction}",
            f"Kotak biru terdeteksi di ROI ({obstacle.confidence:.2f}).",
        )

    if not state.photo_captured:
        yellow_targets = [
            detection for detection in in_roi
            if detection.role == "yellow_square"
            and detection.height >= config.PHOTO_MIN_HEIGHT_PX
        ]
        if yellow_targets:
            target = max(yellow_targets, key=lambda detection: detection.height)
            hsv_confirmed = any(
                contour_overlaps_box(
                    contour,
                    (target.x1, target.y1, target.x2, target.y2),
                )
                for contour in yellow_contours
            )
            if not config.REQUIRE_HSV_CONFIRMATION or hsv_confirmed:
                return MissionDecision(
                    "FOTO KOTAK KUNING",
                    "Target kuning sudah dekat dan berada di area misi.",
                    capture_photo=True,
                )
            return MissionDecision(
                "TARGET DEKAT - CEK HSV",
                "Deteksi model belum dikonfirmasi mask warna kuning.",
            )

    blue_buoys = [
        detection for detection in in_roi
        if detection.role == "blue_buoy"
        and detection.height >= config.FINISH_MIN_HEIGHT_PX
    ]
    if blue_buoys:
        if not state.photo_captured:
            return MissionDecision(
                "FOTO BELUM SELESAI",
                "Buoy finis dekat, tetapi kotak kuning belum difoto.",
            )
        state.finished = True
        return MissionDecision(
            "FINISH",
            "Buoy biru finis terdeteksi dekat di ROI.",
            mission_complete=True,
        )

    return MissionDecision("LANJUT / AMATI", "Belum ada target misi dekat di ROI.")
