# Konfigurasi dan kamera

Nilai bersama berada di `src/config.py`. Default dapat dioverride lewat
environment variable untuk parameter yang sering berubah saat uji coba.

## Sumber video

`BUOY_SOURCE` memilih webcam atau file:

```powershell
$env:BUOY_SOURCE = "0"                         # Kamera pertama
$env:BUOY_SOURCE = "1"                         # Kamera kedua (jika ada)
$env:BUOY_SOURCE = "D:\video\uji.mp4"           # File video pilihan
python -m src.pipeline
```

Jika tidak diisi, sumber default adalah `1203.mp4` di folder Practice. Video
itu hanya input uji. Saat memakai webcam, OpenCV diminta menggunakan dimensi
capture 640x640, FPS 24, dan buffer satu frame; driver kamera boleh mengabaikan
permintaan ini.

## Resolusi 640x640 tanpa peregangan

`FRAME_WIDTH` dan `FRAME_HEIGHT` menentukan kanvas pemrosesan dan preview.
Default keduanya 640. `prepare_frame()` mempertahankan rasio aspek dengan cara:

1. Menghitung skala yang membuat gambar muat di kanvas.
2. Mengecilkan gambar dengan `INTER_AREA` (atau membesarkannya dengan
   `INTER_LINEAR`).
3. Meletakkan gambar di tengah kanvas berwarna abu-abu (nilai 114).

Contoh video 1280x720 diubah menjadi 640x360 dan diberi padding 140 piksel di
atas serta bawah. Dengan begitu lingkaran tidak berubah menjadi oval. Frame
yang diproses, dipakai HSV, dan ditampilkan memiliki ukuran kanvas yang sama.

Override ukuran kanvas, jika dibutuhkan:

```powershell
$env:BUOY_FRAME_WIDTH = "640"
$env:BUOY_FRAME_HEIGHT = "640"
```

## FPS

`BUOY_FPS` adalah batas maksimum laju loop, default 24:

```powershell
$env:BUOY_FPS = "24"
```

Nilai FPS dan dimensi kanvas harus lebih besar dari nol; program berhenti
dengan `ValueError` jika konfigurasi tersebut tidak valid.

`wait_for_next_frame()` menunggu sisa waktu dari budget 1/FPS setelah proses
frame. Ini membatasi program agar tidak memproses lebih dari target. Bila
inferensi dan pemrosesan lebih lama dari sekitar 41.7 ms per frame, FPS aktual
akan lebih rendah dari 24; batas target bukan jaminan kecepatan minimum.
Semua preview modular menampilkan FPS loop aktual, bukan sekadar angka target.
HUD juga menampilkan waktu proses per frame (ms) dan ukuran frame. FPS
dihaluskan agar lebih mudah dibaca; waktu proses dihitung dari awal pembacaan
frame sampai tahap pemrosesan visual selesai, sebelum HUD.

## Warm-up model

Modul deteksi OpenVINO, estimasi jarak, dan pipeline menjalankan inferensi
warm-up selama 20 detik sebelum preview. `BUOY_WARMUP_SECONDS` mengatur
durasinya; gunakan 0 untuk menonaktifkannya:

```powershell
$env:BUOY_WARMUP_SECONDS = "20"
python -m src.pipeline
```

Countdown dicetak ke terminal per detik. Pada webcam, frame selama persiapan
dibaca dan dibuang agar buffer tidak tertinggal. Pada file video, program
membaca serta menjalankan inferensi pada frame, lalu mengembalikan posisi
capture ke posisi awal supaya preview tetap mulai dari awal. Jika file mencapai
EOF selama warm-up, pemrosesan mengulang file dari posisi awal.

Warm-up dapat membantu biaya awal load/kompilasi OpenVINO dan inferensi pertama.
Ini bukan preprocessing yang menyimpan hasil deteksi untuk seluruh video.
Beban inferensi per frame tetap sama setelah preview muncul; jika lag
berlanjut, turunkan FPS target, ukuran inferensi, atau gunakan device yang
tersedia.

## Konfigurasi model

- `BUOY_MODEL`: path ke folder model OpenVINO atau file XML; default
  `best_openvino_model`.
- `BUOY_CONFIDENCE`: ambang confidence, default 0.35.
- `BUOY_IMAGE_SIZE`: ukuran inferensi YOLO, default 640.
- `BUOY_DEVICE`: device OpenVINO yang diminta Ultralytics, default `intel:cpu`.

```powershell
$env:BUOY_CONFIDENCE = "0.40"
$env:BUOY_DEVICE = "CPU"
python -m src.detection
```

## Pilihan untuk komputer lambat

1. Pastikan ukuran frame tetap 640x640 dan hanya buka modul yang sedang diuji.
   Pipeline penuh juga menjalankan dua mask warna setiap frame.
2. Turunkan `BUOY_FPS`, misalnya menjadi 15, jika inferensi/preview tersendat.
3. Naikkan confidence sedikit untuk mengurangi box lemah; ini dapat
   menghilangkan deteksi objek yang kecil atau blur.
4. Uji satu sumber video atau kamera; tutup aplikasi lain yang memakai kamera.
5. Bila CPU OpenVINO tidak mendukung target FPS, gunakan device OpenVINO yang
   benar-benar tersedia dan valid di komputer tersebut.
6. Jendela mask menambah kerja tampilan; biarkan mati (default) saat
   menjalankan pipeline normal. Aktifkan hanya saat debug:

   ```powershell
   $env:BUOY_SHOW_MASKS = "1"
   ```

Resolusi 640x640 merupakan target kanvas, bukan jaminan kamera menangkap sensor
native 640x640. Rasio gambar tetap dijaga.
