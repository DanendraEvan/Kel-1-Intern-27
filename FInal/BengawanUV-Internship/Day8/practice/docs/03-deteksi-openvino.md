# Deteksi objek OpenVINO

Implementasi berada di `src/detection.py` dan memakai paket Ultralytics sebagai
loader/inference wrapper untuk model OpenVINO. Model disimpan sebagai pasangan
`best.xml` dan `best.bin` dalam `best_openvino_model/`.

## `OpenVINODetector`

Constructor menerima path model, confidence, ukuran inferensi, dan device.
Model dicek keberadaannya sebelum `YOLO(..., task="detect")` dipanggil. Bila
paket/runtime OpenVINO tidak ada, error import/inference diteruskan dengan jelas.

`detect(frame)` menjalankan `model.predict()` pada satu frame BGR:

- `conf`: confidence minimum.
- `imgsz`: ukuran input inferensi.
- `device`: device runtime yang diminta.
- `verbose=False`: menekan log per-frame.

Setiap box disalin ke `Detection`:

| Field | Arti |
|---|---|
| `class_id` | indeks kelas model |
| `label` | nama mentah, misalnya `bb` |
| `role` | peran dari `CLASS_TO_ROLE` |
| `confidence` | keyakinan model 0..1 |
| `x1, y1, x2, y2` | koordinat bounding box pada frame input |
| `center` | titik tengah box |
| `width`, `height` | ukuran box dalam piksel |

`draw_detections(frame, detections)` menggambar kotak dan teks label/role.
Fungsi ini memodifikasi frame yang diberikan dan mengembalikannya.

## Pemetaan kelas

Metadata model menunjukkan kelas `bb`, `bg`, `br`, `sb`, `sy`. Konfigurasi saat
ini menafsirkan:

| Label | Role asumsi |
|---|---|
| `bb` | buoy biru (`blue_buoy`) |
| `bg` | buoy hijau (`green_buoy`) |
| `br` | buoy merah (`red_buoy`) |
| `sb` | kotak biru (`blue_box`) |
| `sy` | kotak kuning (`yellow_square`) |

Pemetaan dapat diganti di `src/config.py`. Validasi nama kelas terhadap
dataset/foto anotasi sebelum memakai hasilnya untuk misi; jika role salah,
aturan keputusan juga akan salah.

## Uji mandiri

```powershell
python -m src.detection
```

Command tersebut menggunakan sumber dari `BUOY_SOURCE`, menyiapkan frame ke
kanvas sesuai konfigurasi, melakukan warm-up selama `BUOY_WARMUP_SECONDS`
(default 20), lalu melakukan inferensi dan menampilkan preview langsung.
Countdown warm-up terlihat di terminal. File video dikembalikan ke posisi
semula seusai warm-up; webcam mulai preview dari frame live terbaru. Tekan `q`
untuk keluar. Tidak ada file video output.
