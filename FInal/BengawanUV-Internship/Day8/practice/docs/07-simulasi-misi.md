# Simulasi misi berbasis object detection

Jalankan dari folder `Day8/Practice`:

```powershell
python -m src.simulasi_misi
```

Simulator membaca sumber yang sama dengan pipeline melalui `BUOY_SOURCE`
(default `1203.mp4`), menyiapkan frame ke kanvas 640x640, lalu menjalankan
`OpenVINODetector` pada setiap frame. Atur input seperti webcam pertama:

```powershell
$env:BUOY_SOURCE = "0"
python -m src.simulasi_misi
```

Model melakukan warm-up sesuai `BUOY_WARMUP_SECONDS` sebelum preview. Saat
menggunakan file video, posisi file dikembalikan ke awal sesudah warm-up.
Preview menampilkan hasil deteksi, tahap misi, dan rekomendasi steering /
throttle.

## Urutan misi dan dasar keputusan

1. **Tiga gate merah-hijau.** Controller mencari pasangan buoy hijau di kiri
   dan merah di kanan. Titik tengah pasangan menjadi sasaran penyelarasan.
   Gate dihitung terlewati ketika bounding box pasangan mencapai area bawah
   frame. Setelah satu gate, controller menunggu pasangan bergerak menjauh ke
   atas frame sebelum menghitung gate berikutnya.
2. **Hindari box biru dari kanan.** Box biru menggantikan bola hitam pada
   sketsa. Selama box terdeteksi, rekomendasi kemudi diarahkan agar box berada
   ke sisi kiri gambar, sehingga kapal diarahkan untuk melewatinya dari sisi
   kanan. Deteksi box di area bawah frame menandai obstacle terlewati.
3. **Foto kotak kuning.** Setelah obstacle, controller mencari kotak kuning.
   Foto diambil ketika bounding box cukup tinggi dan bagian bawahnya mencapai
   area dekat. Satu frame input disimpan ke `captures/simulation/`.
4. **Finish tiga buoy biru.** Setelah foto, controller mencari setidaknya tiga
   buoy biru, menyelaraskan rekomendasi kemudi ke pusatnya, lalu menyatakan
   misi selesai ketika bounding box gate mencapai area bawah frame.

Tahapan dan arah kemudi ditentukan oleh deteksi dan ukuran/posisi bounding
box pada gambar. Tidak ada waypoint atau koordinat objek tersembunyi yang
dipakai untuk menentukan aksi. Ambang dan rasio frame saat ini adalah aturan
heuristik, bukan pengukuran posisi kapal di dunia nyata.

## Alur pemrosesan

```text
Video/webcam -> prepare_frame -> OpenVINODetector.detect
                                      |
                                      v
                         VisionMissionController.update
                                      |
                                      v
                 rekomendasi kemudi + overlay preview
```

`VisionMissionController` mengonsumsi daftar `Detection` dan dimensi frame.
`main()` bertanggung jawab membaca frame, menjalankan inferensi, meneruskan
hasil deteksi ke controller, menampilkan overlay/HUD, dan menyimpan foto.

## Kontrol keyboard

- `space`: pause/resume preview.
- `r`: reset tahapan controller; jika input berupa file, putar ulang dari awal.
- `q`: keluar.

Reset pada webcam hanya mereset tahapan misi karena sumber live tidak bisa
diputar ulang. Saat input file mencapai akhir, preview berhenti; tekan `r`
sebelum akhir jika ingin mengulang.

## Batas simulasi

Ini adalah **simulasi keputusan dari video/webcam**, bukan simulator fisika.
Nilai steering dan throttle hanya rekomendasi yang ditampilkan; program tidak
mengirim command ke autopilot, menggerakkan kapal virtual, atau mengubah
lintasan video. Karena itu, objek yang tidak terlihat atau tidak berhasil
dideteksi tidak dapat memicu tahap misi terkait.

Aturan "terlewati" berdasarkan posisi bounding box pada frame hanyalah
pendekatan visual. Gerak kamera, perspektif, letterbox, objek yang tertutup,
atau deteksi yang terputus-putus dapat membuat tahapan maju terlalu awal atau
terlambat. Pastikan pemetaan label di `src/config.py` cocok dengan dataset,
dan evaluasi hasil deteksi pada rekaman yang benar-benar memuat seluruh objek
misi. Video uji `1203.mp4` tidak otomatis membuktikan setiap tahap—khususnya
box biru, kotak kuning, dan gate finish—jika objek tersebut tidak muncul di
rekaman.

Untuk menguji dinamika kapal, arus, momentum, tabrakan, motor, sensor, atau
komunikasi autopilot, gunakan simulator fisika/SITL terpisah. Jangan
menganggap rekomendasi pada preview ini sebagai validasi keselamatan atau
perintah siap pakai untuk kapal nyata.
