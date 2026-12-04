# Pemrosesan citra: ROI, HSV, mask, kontur

Semua fungsi berikut bekerja pada frame yang sama, setelah
`src.kamera.prepare_frame()` mengubahnya ke kanvas konfigurasi.

## HSV - `src/hsv.py`

`color_bounds(color)` mengambil batas bawah dan atas dari `HSV_RANGES`.
Warna yang tidak dikenal menghasilkan `ValueError`.

`threshold_color(frame, color)` mengubah frame BGR ke HSV lalu memakai
`cv2.inRange()`. Nilai output mask adalah 0 (di luar warna) atau 255 (masuk).
OpenCV memakai Hue 0..179, Saturation dan Value 0..255.

Jalankan alat tuning trackbar:

```powershell
python -m src.hsv blue
python -m src.hsv yellow
```

`create_trackbars()` membuat enam slider, dan `read_trackbars()` membacanya.
Rentang H/S/V akan diurutkan bila nilai minimum melewati maksimum. Setelah
keluar dengan `q`, batas yang sedang dipakai dicetak agar dapat disalin ke
`src/config.py`. Rentang awal bukan hasil kalibrasi untuk semua kamera.

## Mask - `src/mask.py`

`clean_mask(frame, color)` mengambil hasil HSV lalu melakukan:

1. `MORPH_OPEN`: mengurangi bintik/noise kecil.
2. `MORPH_CLOSE`: menyambung lubang kecil dalam area warna.

Kernel persegi dan jumlah iterasi diatur melalui `MASK_KERNEL_SIZE` dan
`MASK_MORPH_ITERATIONS`. Perubahan kernel besar bisa menghapus target kecil.

```powershell
python -m src.mask blue
python -m src.mask yellow
```

## ROI - `src/roi.py`

ROI default berbentuk poligon relatif terhadap ukuran frame, dengan fokus pada
bagian bawah-tengah. Koordinat tersimpan sebagai rasio 0..1, jadi tetap
menyesuaikan dimensi kanvas:

- `polygon_pixels(shape, polygon)`: ubah titik rasio menjadi piksel.
- `point_in_roi(point, shape, polygon)`: periksa titik dengan
  `cv2.pointPolygonTest`.
- `crop_roi(frame, polygon)`: hasilkan gambar dengan area luar ROI hitam.
- `draw_roi(frame, polygon)`: gambar garis ROI pada frame.

Pipeline memutuskan apakah sebuah objek berada di ROI berdasarkan **center**
bounding box, bukan seluruh luas box. Jalankan preview ROI:

```powershell
python -m src.roi
```

## Kontur - `src/kontur.py`

`find_contours(mask, min_area)` mengambil kontur eksternal lalu mengabaikan
area lebih kecil dari ambang. Setiap kontur menjadi `ContourCandidate` dengan
posisi, ukuran, area, dan properti titik tengah.

`contour_overlaps_box(candidate, box, minimum_overlap)` memeriksa berapa bagian
kotak kontur yang beririsan dengan box deteksi. Pipeline memakainya untuk
memastikan target kotak kuning tidak hanya dikenal oleh model, tetapi juga
memiliki piksel warna kuning yang bertumpang-tindih.

`draw_contours()` menggambar kandidat. Uji preview:

```powershell
python -m src.kontur blue
python -m src.kontur yellow
```

Mask berbasis warna rentan perubahan cahaya, pantulan, white balance, dan
bayangan. Mask menjadi konfirmasi tambahan, bukan pengganti detektor.
