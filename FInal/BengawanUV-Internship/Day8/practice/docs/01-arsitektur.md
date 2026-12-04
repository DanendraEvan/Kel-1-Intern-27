# Arsitektur dan alur frame

Project ini mempertahankan bentuk latihan Day3: satu modul untuk tiap tahap,
dan `src/pipeline.py` hanya mengatur urutannya. Preview memakai `cv2.imshow`
langsung dari frame yang sedang diproses. Program tidak membuat file video
render dan tidak mengirim kontrol ke autopilot.

## Alur setiap frame

1. `src.kamera.open_camera()` membuka webcam atau file video.
2. `capture.read()` mengambil frame berikutnya.
3. `src.kamera.prepare_frame()` memasukkan frame ke kanvas 640x640 dengan
   letterbox agar rasio aslinya tidak berubah.
4. Pada modul yang memakai model, `warmup_detector()` menjalankan inferensi
   awal selama durasi konfigurasi. Webcam membuang frame persiapan; file video
   dikembalikan ke posisi semula setelah warm-up.
5. `OpenVINODetector.detect()` menjalankan model dan menghasilkan daftar objek
   berupa `Detection`.
6. `clean_mask()` membuat mask biru dan kuning; `find_contours()` mencari
   komponen warna untuk membantu verifikasi hasil deteksi.
7. `evaluate_mission()` menerapkan ROI, aturan jarak-dekat berbasis ukuran
   bounding box, dan state foto/finish.
8. `draw_roi()`, `draw_detections()`, kontur, jarak, dan aksi digambar ke
   salinan frame.
9. `PerformanceMonitor` menghitung FPS aktual yang dihaluskan, waktu proses
   frame dalam milidetik, dan ukuran frame, lalu menggambar HUD.
10. `cv2.imshow()` menampilkan preview live. `wait_for_next_frame()` membatasi
   frekuensi loop ke maksimal FPS target dan membaca tombol `q`.

Jendela utama preview selalu aktif. Dua jendela mask debug opsional tidak
ditampilkan secara default; set `BUOY_SHOW_MASKS=1` untuk tuning.

Semua koordinat setelah tahap 3 berada pada kanvas 640x640. Padding letterbox
ikut menjadi bagian frame dan ROI; deteksi model, HSV, dan overlay memakai
koordinat kanvas yang sama.

## Diagram ketergantungan

```text
config
  |-- kamera -> prepare_frame -> semua tahap berikut
  |-- detection -> Detection
  |-- hsv -> mask -> kontur
  |-- roi --------------------\
  |-- jarak_buoy               +-> pipeline -> preview langsung
  `-- keputusan <- Detection -/
```

## Pola modular

Setiap modul vision punya fungsi inti yang dapat di-import untuk eksperimen
atau tes tanpa membuka pipeline penuh. Modul yang perlu preview juga memiliki
`main()` sendiri dan bisa dijalankan dengan `python -m src.nama_modul`.
`src.keputusan` adalah fungsi logika murni: ia tidak membuka kamera atau
menggambar jendela, sehingga mudah dites menggunakan data sintetis.

Semua entry point preview memakai `src/performa.py`. Baris pertama HUD
menampilkan FPS aktual (rata-rata bergerak) dibanding batas target dan waktu
proses per frame. Baris kedua menunjukkan ukuran frame. FPS dihitung dari
jarak waktu antar awal frame, sehingga mencerminkan laju loop termasuk
pembatas FPS; waktu proses mengukur capture dan pengolahan hingga sebelum HUD
digambar.

## Batas program

- Perintah seperti `HINDARI KE KIRI` adalah label rekomendasi di layar saja.
- Warm-up hanya membantu menginisialisasi model/runtime dan memproses contoh
  frame. Ia tidak menyimpan hasil untuk semua frame berikutnya dan tidak
  mengurangi beban inferensi berkelanjutan.
- Penyimpanan foto target sebagai JPG memang dilakukan saat event foto; video
  hasil pemrosesan tidak direkam.
- Ukuran kotak sebagai proxy "dekat" bergantung pada resolusi kanvas, posisi
  kamera, dan ukuran target. Kalibrasi lapangan tetap diperlukan.
- Nama role kelas adalah asumsi dari label singkat dataset, bukan sesuatu yang
  dapat dipastikan dari file model saja.
