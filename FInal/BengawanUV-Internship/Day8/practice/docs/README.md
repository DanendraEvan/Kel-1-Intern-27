# Dokumentasi Day 8

Dokumentasi ini menjelaskan implementasi di `src/`, cara menjalankannya sebagai
preview live, konfigurasi performa, asumsi misi, dan keterbatasan estimasi jarak.
Mulai dari [arsitektur dan urutan frame](01-arsitektur.md).

## Daftar dokumen

1. [Arsitektur dan alur frame](01-arsitektur.md) - struktur modul dan urutan
   pemrosesan real-time.
2. [Konfigurasi dan kamera](02-konfigurasi-kamera.md) - sumber video, ukuran
   640x640, letterbox, FPS, warm-up, dan pengaturan model.
3. [Deteksi OpenVINO](03-deteksi-openvino.md) - inferensi, struktur deteksi,
   visualisasi, dan pemetaan label.
4. [Pemrosesan citra](04-pemrosesan-citra.md) - HSV, mask, morfologi, ROI,
   dan kontur.
5. [Jarak dan keputusan misi](05-jarak-dan-misi.md) - kalibrasi, obstacle,
   foto target kuning, dan buoy finish.
6. [Menjalankan dan menguji](06-menjalankan-menguji.md) - perintah, tes,
   troubleshooting, dan batasan keselamatan.
7. [Simulasi misi](07-simulasi-misi.md) - simulasi keputusan berbasis deteksi
   pada video/webcam dan batas validasinya.

## Peta file kode

| File | Tanggung jawab |
|---|---|
| `src/config.py` | Nilai konfigurasi bersama, nama kelas, ROI, kalibrasi |
| `src/kamera.py` | Membuka input, mengubah ukuran frame, membatasi loop FPS |
| `src/performa.py` | Mengukur FPS aktual, waktu proses, dan ukuran frame; menggambar HUD |
| `src/detection.py` | Membaca model OpenVINO dan menghasilkan bounding box |
| `warmup_detector()` | Memanaskan inferensi dan mengembalikan video file ke posisi awal |
| `src/hsv.py` | Threshold warna HSV dan kontrol trackbar |
| `src/mask.py` | Membersihkan mask dengan operasi morfologi |
| `src/roi.py` | Membuat dan menggambar region of interest |
| `src/kontur.py` | Mengambil kontur dan mencocokkannya dengan bounding box |
| `src/jarak_buoy.py` | Rumus estimasi jarak dan preview deteksi |
| `src/keputusan.py` | Aturan keputusan berprioritas untuk state misi |
| `src/pipeline.py` | Menggabungkan modul dan menampilkan preview langsung |
| `src/simulasi_misi.py` | Kamera virtual, OpenVINO detection, controller reaktif, dan model gerak sederhana |
| `tests/test_vision.py` | Tes fungsi ROI, mask, jarak, dan keputusan |
