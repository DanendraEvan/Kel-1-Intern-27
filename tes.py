import cv2
import os
import time
from ultralytics import YOLO

# ===========================
# KONFIGURASI
# ===========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_int8_openvino_model")
VIDEO_PATH = os.path.join(BASE_DIR, "1206.mp4")

IMGSZ = 512
CONF = 0.10
CPU_LIMIT = 1.0

# Sesuaikan nama kelas dengan label di modelmu
CLASS_HIJAU = "bg"
CLASS_MERAH = "br"

# Konfigurasi estimasi jarak (sesuaikan hasil kalibrasi)
KNOWN_WIDTH = 20.0    # Diameter asli bola (cm)
FOCAL_LENGTH = 800.0  # Focal length hasil kalibrasi

# ===========================
# BUKA VIDEO & LOAD MODEL
# ===========================

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"ERROR: Video gagal dibuka! Path: {VIDEO_PATH}")
    exit()

model = YOLO(MODEL_PATH)

# ===========================
# LOOP VIDEO
# ===========================

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video selesai.")
        break

    start = time.perf_counter()

    results = model(
        frame,
        imgsz=IMGSZ,
        conf=CONF,
        device="cpu",
        verbose=False
    )

    infer_time = time.perf_counter() - start

    if CPU_LIMIT < 1.0:
        sleep_time = infer_time * ((1.0 / CPU_LIMIT) - 1.0)
        time.sleep(sleep_time)

    total_time = time.perf_counter() - start
    fps = 1.0 / total_time if total_time > 0 else 0

    # ===========================
    # CARI BOLA HIJAU (KIRI) & MERAH (KANAN) TERDEKAT
    # ===========================
    annotated = results[0].plot()
    frame_h, frame_w = annotated.shape[:2]
    cam_center_x = frame_w // 2
    cam_origin = (cam_center_x, frame_h)

    best_green = None  # Format: (cx, cy, y2, pixel_w)
    best_red = None    # Format: (cx, cy, y2, pixel_w)

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        pixel_w = x2 - x1

        # Pilih bola dengan y2 terbesar (paling bawah di layar = paling dekat)
        if cls_name == CLASS_HIJAU:
            if best_green is None or y2 > best_green[2]:
                best_green = (cx, cy, y2, pixel_w)

        elif cls_name == CLASS_MERAH:
            if best_red is None or y2 > best_red[2]:
                best_red = (cx, cy, y2, pixel_w)

    # ===========================
    # VISUALISASI TITIK TENGAH & JARAK
    # ===========================
    # Gambar garis vertikal tipis sebagai patokan tengah kamera
    cv2.line(annotated, (cam_center_x, 0), (cam_center_x, frame_h), (255, 255, 255), 1, cv2.LINE_AA)

    if best_green is not None and best_red is not None:
        gx, gy, _, gw = best_green
        rx, ry, _, rw = best_red

        # Pastikan bola hijau memang di kiri bola merah (mencegah salah pasang)
        if gx < rx:
            # 1. Hitung titik tengah (midpoint)
            mid_x = (gx + rx) // 2
            mid_y = (gy + ry) // 2

            # 2. Hitung estimasi jarak masing-masing bola & rata-rata jarak ke titik tengah
            dist_green = (KNOWN_WIDTH * FOCAL_LENGTH) / gw if gw > 0 else 0
            dist_red = (KNOWN_WIDTH * FOCAL_LENGTH) / rw if rw > 0 else 0
            dist_mid = (dist_green + dist_red) / 2.0

            # 3. Hitung selisih posisi titik tengah terhadap tengah kamera (piksel)
            # Negatif = titik tengah di kiri kamera, Positif = di kanan kamera
            offset_x = mid_x - cam_center_x

            # Garis penghubung bola hijau <-> bola merah
            cv2.line(annotated, (gx, gy), (rx, ry), (0, 255, 255), 2, cv2.LINE_AA)

            # Garis arah dari kamera ke titik tengah gerbang
            cv2.line(annotated, cam_origin, (mid_x, mid_y), (255, 0, 255), 2, cv2.LINE_AA)

            # Tandai titik tengah dengan lingkaran magenta
            cv2.circle(annotated, (mid_x, mid_y), 7, (255, 0, 255), -1)
            cv2.circle(annotated, (mid_x, mid_y), 11, (255, 255, 255), 2)

            # Tampilkan info jarak & offset di dekat titik tengah
            info_text = f"Mid: {dist_mid:.1f} cm | ErrX: {offset_x:+d}px"
            cv2.putText(
                annotated,
                info_text,
                (mid_x - 90, mid_y - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                4,
                cv2.LINE_AA
            )
            cv2.putText(
                annotated,
                info_text,
                (mid_x - 90, mid_y - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

    # ===========================
    # INFO FPS & INFERENCE
    # ===========================
    cv2.putText(annotated, f"FPS : {fps:.2f}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(annotated, f"Inference : {infer_time * 1000:.1f} ms", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("OpenVINO CPU - Gate Midpoint", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Program selesai.")