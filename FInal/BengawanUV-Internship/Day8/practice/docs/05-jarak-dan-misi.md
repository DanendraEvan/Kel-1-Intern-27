# Jarak buoy dan keputusan misi

Implementasi jarak ada di `src/jarak_buoy.py`; state dan aturan misi ada di
`src/keputusan.py`.

## Estimasi jarak

Kamera monocular biasa tidak mengetahui jarak meter dari satu bounding box
saja. `estimate_distance_m()` memakai pendekatan pinhole:

```text
distance_m = real_width_m * focal_length_px / pixel_width
```

`calibrate_focal_length_px()` menghitung focal length dalam piksel dari
buoy yang lebar nyatanya dan jaraknya diketahui:

```text
focal_length_px = pixel_width * known_distance_m / real_width_m
```

Isi `KNOWN_BUOY_WIDTH_M` dan `CAMERA_FX_PX` di config setelah kalibrasi. Tanpa
keduanya program hanya menampilkan `jarak: atur kalibrasi`; ia tidak mengarang
nilai jarak. Konsistensi ukuran frame, zoom, kamera, dan orientasi target
penting untuk hasil yang masuk akal. Estimasi ini tetap pendekatan, bukan
pengukuran sensor jarak.

`estimate_detection_distance()` hanya menghitung untuk role buoy. Modul preview
mandiri dapat dijalankan dengan `python -m src.jarak_buoy`.

## State dan keputusan

`MissionState` menyimpan dua flag:

- `photo_captured`: apakah event foto target sudah selesai.
- `finished`: apakah state finish sudah tercapai.

`MissionDecision` berisi aksi untuk display, alasan, flag event foto, dan flag
finish. `evaluate_mission()` menerima deteksi, dimensi frame, state, dan kontur
kuning.

Urutan aturan:

1. Jika state sudah finish, kembalikan `SELESAI`.
2. Pilih deteksi yang pusatnya ada dalam ROI.
3. Jika ada kotak biru (`blue_box`), keluarkan rekomendasi `HINDARI KE ...`.
   Obstacle diberi prioritas tertinggi.
4. Jika foto belum dilakukan, cari kotak kuning (`yellow_square`) yang tinggi
   bounding box-nya minimal `PHOTO_MIN_HEIGHT_PX`. Tinggi box merupakan proxy
   bahwa kotak cukup dekat. Dengan `REQUIRE_HSV_CONFIRMATION=True`, kontur HSV
   kuning juga harus overlap dengan box sebelum memicu event foto.
5. Setelah foto, cari buoy biru (`blue_buoy`) di ROI dengan tinggi box minimal
   `FINISH_MIN_HEIGHT_PX`; jika cocok, ubah state ke finish.
6. Jika tak ada kondisi, kembalikan `LANJUT / AMATI`.

Ambang ukuran adalah piksel pada kanvas 640x640. Sesuaikan lewat uji video
representatif, sebab kamera, bidang pandang, dan ukuran objek memengaruhi
ukuran pixel. Ambang ini tidak setara jarak fisik.

## Pengambilan foto

`src.pipeline.save_photo()` menyimpan frame saat event foto ke folder
`captures/` sebagai JPG dengan timestamp. Ini file foto diam yang memang
diperlukan misi. Tidak ada output video hasil render.

## Hindari ditafsirkan sebagai kendali

Keputusan obstacle hanya memberi arah rekomendasi dari letak horizontal box
terhadap frame. Ia belum menghitung lintasan, batas aman, gerak kapal, atau
menutup loop dengan aktuator. Uji sebagai alat bantu visual terlebih dahulu;
jangan menghubungkan hasil aksi ke autopilot tanpa sistem keselamatan dan
validasi navigasi tersendiri.
