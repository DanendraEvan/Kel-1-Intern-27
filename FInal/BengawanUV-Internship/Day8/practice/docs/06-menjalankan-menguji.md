# Menjalankan, menguji, dan troubleshooting

## Instalasi

Jalankan command dari folder `Day8/Practice` agar `python -m src...` dapat
menemukan package:

```powershell
python -m pip install -r requirements.txt
```

Model `best_openvino_model/best.xml` dan `best.bin` sudah berada di folder
project; tidak perlu mengekspor model lagi. Runtime OpenVINO dan versi
Ultralytics yang sesuai tetap diperlukan untuk inferensi.

## Preview pipeline langsung

Video testing default:

```powershell
python -m src.pipeline
```

Webcam:

```powershell
$env:BUOY_SOURCE = "0"
python -m src.pipeline
```

Sumber lain:

```powershell
$env:BUOY_SOURCE = "D:\video\uji.mp4"
python -m src.pipeline
```

Preview ditampilkan di jendela OpenCV dan diproses per-frame. Tekan `q` pada
jendela preview untuk keluar. Video tidak dirender/disimpan; hanya foto event
kotak kuning yang disimpan di `captures/`.
Untuk melihat jendela mask selama tuning, set `$env:BUOY_SHOW_MASKS = "1"`;
default-nya nonaktif untuk mengurangi beban tampilan.

Perintah deteksi, jarak, dan pipeline memulai warm-up model selama 20 detik.
Countdown per detik tampil di terminal. File video diproses untuk warm-up lalu
di-seek kembali ke posisi semula; webcam membuang frame persiapan. Untuk
mengubah durasi atau melewatinya:

```powershell
$env:BUOY_WARMUP_SECONDS = "10"
# Nilai 0 mematikan warm-up:
$env:BUOY_WARMUP_SECONDS = "0"
```

## Uji tiap bagian

```powershell
python -m src.kamera
python -m src.detection
python -m src.roi
python -m src.hsv blue
python -m src.mask yellow
python -m src.kontur blue
python -m src.jarak_buoy
python -m src.simulasi_misi
```

`kamera`, `ROI`, `HSV`, `mask`, `kontur`, deteksi, dan jarak menggunakan sumber
yang sama dan menampilkan frame yang sudah disesuaikan ke kanvas 640x640.
Setiap preview menampilkan HUD FPS aktual, waktu proses per frame (ms), dan
ukuran frame. Detail cara hitung tersedia di [arsitektur](01-arsitektur.md).

`src.simulasi_misi` menjalankan model OpenVINO pada setiap frame dari sumber
`BUOY_SOURCE` (video atau webcam) dan menampilkan rekomendasi kemudi berbasis
deteksi, bukan waypoint. Rekomendasi tidak menggerakkan kapal maupun mengubah
video. Gunakan space untuk pause, `r` untuk reset tahapan misi, dan `q` untuk
keluar. Baca [dokumentasi simulasi](07-simulasi-misi.md) untuk alur dan
batasannya.

## Tes tanpa kamera dan model

```powershell
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

Unit test menggunakan array sintetis untuk memastikan letterbox, mask/contour,
ROI, rumus jarak, prioritas obstacle, foto target dekat, dan finish.

## Masalah umum

### Jendela tidak terbuka atau langsung menutup

- Pastikan `BUOY_SOURCE` menunjuk indeks webcam atau path yang benar.
- Pastikan file bisa dibuka dan aplikasi lain tidak sedang mengunci kamera.
- Bila memakai webcam kedua, coba indeks `1`.

### OpenVINO gagal di-load

- Pastikan instalasi dari `requirements.txt` selesai pada interpreter yang
  sama dengan yang menjalankan program.
- Pastikan `best.xml` dan `best.bin` berada berdampingan dalam folder model.
- Jalankan `python -c "import openvino, ultralytics; print('ok')"` untuk
  memeriksa dua dependency dari terminal environment yang sama.

### FPS di bawah target

24 adalah batas maksimum. FPS aktual lebih rendah jika model inference atau
proses kontur membutuhkan waktu lebih dari 41.7 ms. Coba turunkan
`BUOY_FPS=15`, pastikan hanya pipeline yang berjalan, dan verifikasi device
OpenVINO. Jangan menganggap `device` tersedia hanya karena sudah ditulis di
environment.

### Tidak ada deteksi atau mask warna

- Periksa bahwa asumsi label di `CLASS_TO_ROLE` sesuai dataset.
- Sesuaikan confidence dan gunakan video berisi objek yang cukup jelas.
- Jalankan `python -m src.hsv yellow` atau `blue` untuk mengatur trackbar.
- Sesuaikan area ROI dan ambang ukuran target terhadap tampilan live.

### Jarak tidak muncul

Ini normal sebelum `KNOWN_BUOY_WIDTH_M` dan `CAMERA_FX_PX` dikalibrasi.

## Catatan keselamatan dan batas

Ini pipeline persepsi/preview. Program tidak mengendalikan kapal. Kualitas
deteksi, jarak, arah hindar, serta ambang dekat harus diuji di kondisi cahaya
dan kamera yang akan digunakan.
