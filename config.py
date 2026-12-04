"""Konfigurasi terpusat untuk Final Projek Autonomous Boat (YOLO + Mission Planner)."""

# --------------------------------------------------------- Koneksi Mission Planner / SITL
# SITL Mission Planner di laptop yang sama : "tcp:127.0.0.1:5762"
# SITL Mission Planner di laptop lain      : "tcp:192.168.1.20:5762"
# Pixhawk asli lewat USB                   : "COM5" (Windows) atau "/dev/ttyACM0" (Linux)
ALAMAT = "tcp:127.0.0.1:5762"
BAUD = 115200
ID_PROGRAM = 254  # jangan 255, itu ID default Mission Planner
BATAS_HEARTBEAT = 5.0  # detik tanpa heartbeat sebelum dianggap putus
DRY_RUN = False  # True = tes webcam + YOLO + keputusan tanpa menyambung ke SITL/Pixhawk

# ----------------------------------------------------------------------- Kamera & YOLO
CAMERA_SOURCE = 0  # index 0 = webcam bawaan laptop
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Path ke file model (.pt) atau folder model OpenVINO hasil export Day 4
MODEL_PATH = "models/best.pt"
CONF_THRESHOLD = 0.35
INFER_IMGSZ = 640  # bisa juga (480, 640) jika model OpenVINO di-export dengan 480,640

# Pemetaan nama kelas dari model YOLO (case-insensitive)
LEFT_CLASSES = ("red_buoy", "red", "kiri", "gate_left", "merah")
RIGHT_CLASSES = ("green_buoy", "green", "kanan", "gate_right", "hijau")
GENERIC_CLASSES = ("buoy", "pelampung", "gate", "ball", "bola")
# Jika True dan tidak ada kelas di atas yang cocok (mis. model custom punya nama kelas baru),
# detektor tetap memakai semua kelas yang terdeteksi untuk membentuk gate kiri-kanan.
PAIR_ANY_CLASS_IF_UNMATCHED = True

# ------------------------------------------------------------------------- Batas Aman
BATAS_KECEPATAN = 2.0  # m/s
BATAS_BELOK = 45.0  # derajat/detik
CONTROL_HZ = 5.0  # frekuensi pengiriman perintah MAVLink ke kapal

# ------------------------------------------------------------------ Navigasi Gate (PD)
CRUISE_SPEED = 1.0  # m/s saat lurus mengarah ke tengah gate
MIN_FORWARD_SPEED = 0.35  # m/s saat belok tajam menuju gate
KP_YAW = 35.0  # derajat/detik pada error lateral maksimum (1.0)
KD_YAW = 8.0  # peredam osilasi belokan
DEADZONE_X = 0.05  # toleransi error tengah [-0.05, +0.05] dianggap lurus

# Saat hanya 1 tiang/pelampung terlihat
SINGLE_POST_SPEED = 0.5  # m/s
SINGLE_POST_YAW_RATE = 18.0  # derajat/detik menghindar/mencari pasangan gate

# Saat gate sudah sangat dekat/lebar di frame -> dorong lurus melewati gate
PASS_WIDTH_RATIO = 0.55  # rasio lebar gate terhadap lebar frame
PASS_SPEED = 1.0  # m/s
PASS_DURATION = 2.5  # detik

# Saat objek hilang sementara / mode pencarian
LOST_COAST_SECONDS = 0.35  # tahan perintah terakhir sebentar agar kebal flicker YOLO
SEARCH_FORWARD_SPEED = 0.0  # m/s saat mencari gate (0.0 = putar di tempat)
SEARCH_YAW_RATE = 12.0  # derajat/detik saat mencari gate (positif = putar kanan)
