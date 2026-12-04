import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("BUOY_MODEL", str(PROJECT_DIR / "best_openvino_model")))
RAW_SOURCE = os.getenv("BUOY_SOURCE", str(PROJECT_DIR / "1203.mp4"))
CONFIDENCE = float(os.getenv("BUOY_CONFIDENCE", "0.35"))
IMAGE_SIZE = int(os.getenv("BUOY_IMAGE_SIZE", "640"))
FRAME_WIDTH = int(os.getenv("BUOY_FRAME_WIDTH", "640"))
FRAME_HEIGHT = int(os.getenv("BUOY_FRAME_HEIGHT", "640"))
TARGET_FPS = float(os.getenv("BUOY_FPS", "24"))
WARMUP_SECONDS = int(os.getenv("BUOY_WARMUP_SECONDS", "20"))
SHOW_DEBUG_MASKS = os.getenv("BUOY_SHOW_MASKS", "0").lower() in ("1", "true", "yes", "on")
OPENVINO_DEVICE = os.getenv("BUOY_DEVICE", "intel:cpu")
WINDOW_NAME = "Day8 - OpenVINO Buoy Detection"
CAPTURE_DIR = PROJECT_DIR / "captures"

if FRAME_WIDTH <= 0 or FRAME_HEIGHT <= 0:
    raise ValueError("BUOY_FRAME_WIDTH dan BUOY_FRAME_HEIGHT harus lebih besar dari nol.")
if TARGET_FPS <= 0:
    raise ValueError("BUOY_FPS harus lebih besar dari nol.")
if WARMUP_SECONDS < 0:
    raise ValueError("BUOY_WARMUP_SECONDS tidak boleh kurang dari nol.")

# Label roles are inferred from the dataset abbreviations; verify against labeled samples.
CLASS_TO_ROLE = {
    "bb": "blue_buoy",
    "bg": "green_buoy",
    "br": "red_buoy",
    "sb": "blue_box",
    "sy": "yellow_square",
}

# OpenCV HSV uses H=0..179 and S,V=0..255.
HSV_RANGES = {
    "blue": ((90, 70, 40), (135, 255, 255)),
    "yellow": ((15, 70, 70), (40, 255, 255)),
}
MASK_KERNEL_SIZE = 5
MASK_MORPH_ITERATIONS = 1
MIN_CONTOUR_AREA = 100

# Polygon is normalized (x, y). The lower, central area is the near/decision zone.
DECISION_ROI = ((0.15, 0.38), (0.85, 0.38), (0.98, 1.0), (0.02, 1.0))
PHOTO_MIN_HEIGHT_PX = 90
FINISH_MIN_HEIGHT_PX = 110
REQUIRE_HSV_CONFIRMATION = True

# Set both values after calibrating with a buoy of known physical width.
KNOWN_BUOY_WIDTH_M = None
CAMERA_FX_PX = None
