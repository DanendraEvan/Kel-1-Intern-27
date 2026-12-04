# Day 8 - Object Detection OpenVINO dan Pipeline Misi

Project ini memakai model YOLO26s format OpenVINO dari `best_openvino_model/`.
Strukturnya modular seperti latihan Day 3: kamera, deteksi, ROI, HSV, mask,
kontur, estimasi jarak, keputusan misi, dan pipeline dapat dicoba sendiri.
Semua frame diproses dan dipreview live pada kanvas 640x640 dengan batas loop
maksimal 24 FPS. Preview tidak menghasilkan file video render; `1203.mp4`
hanya sumber uji default. Dokumentasi per modul ada di folder [`docs`](docs/README.md).

## Instalasi dan jalankan

Jalankan dari folder `Day8/Practice`:

```powershell
python -m pip install -r requirements.txt
python -m src.pipeline
```

Default-nya memakai video `1203.mp4`. Untuk webcam pertama:

```powershell
$env:BUOY_SOURCE = "0"
python -m src.pipeline
```

Sebelum preview, modul yang memakai OpenVINO melakukan warm-up inferensi
default 20 detik. Countdown tampil di terminal setiap detik. Untuk file video,
frame selama warm-up diproses lalu posisi dikembalikan ke awal; webcam
membuang frame selama persiapan. Atur lama atau matikan warm-up:

```powershell
$env:BUOY_WARMUP_SECONDS = "10"
# atau matikan:
$env:BUOY_WARMUP_SECONDS = "0"
```

Untuk memilih video lain, isi `BUOY_SOURCE` dengan path file. Tekan `q` untuk
menutup jendela. Foto target kotak kuning yang sudah dekat disimpan di `captures/`.
FPS aktual bisa lebih rendah dari target 24 jika komputer lambat. Turunkan
misalnya ke 15 dengan `$env:BUOY_FPS = "15"` untuk mengurangi beban.
Jendela mask debug dimatikan secara default; aktifkan saat tuning dengan
`$env:BUOY_SHOW_MASKS = "1"`.

## Uji bagian secara terpisah

```powershell
python -m src.kamera
python -m src.detection
python -m src.roi
python -m src.hsv
python -m src.mask
python -m src.kontur
python -m src.jarak_buoy
python -m src.simulasi_misi
```

Modul HSV/mask/kontur menampilkan target biru secara default. Uji warna kuning
dengan menambahkan argumen `yellow`, misalnya `python -m src.mask yellow`.
HSV memiliki trackbar; setelah menekan `q`, salin rentang yang dicetak ke
`src/config.py`. Rentang awal juga ada di file tersebut dan perlu disesuaikan
dengan pencahayaan kamera.
Pipeline utama menampilkan deteksi model, ROI, kontur hasil HSV, rekomendasi
aksi, status foto, serta HUD performa (FPS aktual, waktu proses per frame,
ukuran frame). Modul preview mandiri juga menampilkan HUD performa yang sama.
Warm-up model diterapkan ke deteksi, estimasi jarak, pipeline gabungan, dan
simulasi misi; modul kamera/ROI/HSV/mask/kontur tidak memuat model dan
langsung menampilkan preview.

`src.simulasi_misi` memproses video atau webcam yang dipilih melalui
`BUOY_SOURCE` dengan model OpenVINO pada setiap frame. Tahapan misi—tiga gate
hijau-merah, menghindari box biru dari kanan, memotret kotak kuning, lalu
finish gate tiga buoy biru—dan rekomendasi kemudi dihitung dari bounding box
deteksi, bukan waypoint. Ini adalah simulasi keputusan berbasis penglihatan:
rekomendasi kemudi tidak mengubah gerak kapal atau isi video. Foto target dekat
disimpan di `captures/simulation/`. Tekan `space` untuk pause/resume, `r` untuk
reset tahapan (dan mengulang file video), serta `q` untuk keluar.

## Label model dan asumsi misi

Metadata model mencantumkan kelas `bb`, `bg`, `br`, `sb`, `sy`. Pemetaan awal
di `src/config.py` mengasumsikan `bb/bg/br` adalah buoy biru/hijau/merah,
`sb` kotak biru, dan `sy` kotak kuning. Pastikan dengan gambar berlabel atau
hasil deteksi; ubah `CLASS_TO_ROLE` bila urutan/nama kelas dataset berbeda.

Pipeline memprioritaskan menghindari kotak biru di ROI, memotret kotak kuning
setelah target cukup besar/dekat dan dikonfirmasi mask HSV, lalu menyatakan
finish saat buoy biru terdeteksi dekat. Batas area ROI dan ambang ukuran target
ada di `src/config.py`. Hasil belok/lurus hanya rekomendasi di layar; kode ini
tidak mengirim perintah ke autopilot atau mengendalikan kapal.

## Estimasi jarak buoy

Lebar bounding box saja memberi ukuran relatif, bukan jarak meter. Untuk
estimasi absolut perlu kalibrasi kamera dan diameter buoy yang diketahui:

1. Ukur diameter buoy sebenarnya (`KNOWN_BUOY_WIDTH_M`).
2. Tempatkan buoy pada jarak terukur, lalu catat lebar bounding box dalam piksel.
3. Hitung focal length piksel:
   `focal_px = pixel_width * known_distance_m / real_width_m`.
4. Isi `KNOWN_BUOY_WIDTH_M` dan `CAMERA_FX_PX` di `src/config.py`.

Sesudah itu estimasi menggunakan
`distance_m = real_width_m * focal_px / pixel_width`. Nilai ini pendekatan
pinhole-camera; kalibrasi ulang jika resolusi, zoom, atau kamera berubah.

## Tes

```powershell
python -m unittest discover -s tests
```
