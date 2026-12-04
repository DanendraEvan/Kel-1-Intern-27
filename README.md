# Final Projek — Autonomous Boat (YOLO + Mission Planner SITL)

Sistem kapal autonomous yang menggabungkan:
1. **Deteksi Objek YOLO** (`ultralytics` `.pt` atau folder **OpenVINO** dari Day 4) melalui webcam laptop (`index 0`).
2. **Navigasi Gate** (`GateNavigator`) untuk mencari titik tengah di antara dua pelampung/tiang gate dan mengendalikan arah secara adaptif (PD controller + mode melintas gate + menghindar jika hanya 1 tiang terlihat).
3. **Kontrol Kapal Mission Planner / ArduPilot** via `pymavlink` (`GUIDED`, arming, pengiriman kecepatan & yaw rate `MAV_FRAME_BODY_NED` pada 5 Hz, serta pengaman `HOLD` + `disarm` otomatis saat keluar).

## Susunan File
- `config.py` — Pengaturan koneksi Mission Planner/SITL, webcam, path model YOLO, nama kelas gate, dan batas aman.
- `detector.py` — `YoloGateDetector` untuk inferensi model `.pt` maupun OpenVINO.
- `navigator.py` — `GateNavigator` untuk menghitung kecepatan maju (`m/s`) dan yaw rate (`deg/s`).
- `boat_controller.py` — `BoatController` non-blocking untuk koneksi MAVLink ke Mission Planner SITL atau Pixhawk.
- `main.py` — Loop utama webcam → YOLO → navigasi → Mission Planner + HUD overlay.
- `tests/test_navigator.py` — Unit test logika navigasi dan batas keselamatan.

## Cara Menjalankan

### 1. Siapkan Model YOLO
Salin model hasil training (misalnya `best.pt` atau folder `best_openvino_model/` dari Day 4) ke folder `models/` sehingga menjadi `models/best.pt`, atau sesuaikan `MODEL_PATH` di `config.py`.

### 2. Tes Kamera + YOLO Tanpa Mission Planner (`--dry-run`)
```bash
python main.py --dry-run --model models/best.pt
```
Tekan `SPACE` untuk pause/resume dan `Q` untuk keluar.

### 3. Jalankan Terhubung ke Mission Planner SITL
1. Di **Mission Planner**, buka tab **SIMULATION**, ketik model `motorboat-skid`, lalu klik ikon **Rover** → **Stable** (Mission Planner terhubung di port `5760`, sedangkan Python terhubung di port `5762`).
2. Jalankan program:
```bash
python main.py --port tcp:127.0.0.1:5762 --model models/best.pt
```
Kapal akan otomatis masuk mode `GUIDED`, arm, dan bergerak di peta Mission Planner mengikuti posisi gate dari webcam. Saat menekan `Q` atau `Ctrl+C`, program otomatis memerintahkan `HOLD` dan `disarm`.
