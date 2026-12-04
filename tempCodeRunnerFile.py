import cv2
import os
import time
from ultralytics import YOLO

# ===========================
# KONFIGURASI
# ===========================

# Path relatif ke folder script ini, jadi tetep jalan walau folder dipindah
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_openvino_model")
VIDEO_PATH = os.path.join(BASE_DIR, "/home/dimitri/kuliah/MAGANG BUV/WhatsApp Video 2026-11-27 at 9.03.33 PM.mp4")

IMGSZ = 640  # harus sama dengan imgsz waktu export (boxlomba = 416, dynamic=false)
CONF = 0.70

# 0.5 = sekitar 50% duty cycle
# 1.0 = tidak dibatasi
CPU_LIMIT = 0.9

# ===========================
# BUKA VIDEO
# ===========================

print("Membuka video...")

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Video gagal dibuka!")
    print(f"Path: {VIDEO_PATH}")
    exit()

print("Video berhasil dibuka.")


# ===========================
# LOAD MODEL
# ===========================

print("Loading OpenVINO model...")
print(f"Model: {MODEL_PATH}")

model = YOLO(MODEL_PATH)

print("Model berhasil dimuat.")


# ===========================
# LOOP VIDEO
# ===========================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video selesai.")
        break

    # ===========================
    # INFERENCE
    # ===========================

    start = time.perf_counter()

    results = model(
        frame,
        imgsz=IMGSZ,
        conf=CONF,
        device="cpu",
        verbose=False
    )

    infer_time = time.perf_counter() - start

    # ===========================
    # BATASI CPU
    # ===========================

    if CPU_LIMIT < 1.0:

        sleep_time = infer_time * (
            (1.0 / CPU_LIMIT) - 1.0
        )

        time.sleep(sleep_time)

    total_time = time.perf_counter() - start

    fps = 1.0 / total_time if total_time > 0 else 0


    # ===========================
    # GAMBAR HASIL DETEKSI
    # ===========================

    annotated = results[0].plot()

    cv2.putText(
        annotated,
        f"FPS : {fps:.2f}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated,
        f"Inference : {infer_time * 1000:.1f} ms",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # ===========================
    # TAMPILKAN VIDEO
    # ===========================

    cv2.imshow("OpenVINO CPU", annotated)

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ===========================
# CLEANUP
# ===========================

cap.release()
cv2.destroyAllWindows()

print("Program selesai.")