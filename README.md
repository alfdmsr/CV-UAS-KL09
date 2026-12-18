# Proyek Akhir Computer Vision (P04) - Visual Inspection & Object Measurement

**Kelompok 09** - Mekatronika dan Kecerdasan Buatan, Universitas Pendidikan Indonesia

Sistem inspeksi visual dan pengukuran dimensi permukaan atas kubus berwarna (merah, hijau, biru) secara otomatis menggunakan Python dan OpenCV. Sistem membandingkan dua metode segmentasi (**Otsu Grayscale** vs **Otsu HSV Saturation**) dengan kalibrasi skala piksel-ke-milimeter berbasis koin referensi Rp 200 serta koreksi paralaks geometris.

## Anggota Kelompok & Pembagian Peran

| Nama — NIM                             | Tanggung Jawab                  |
| :------------------------------------- | :------------------------------ |
| [Nailah Khoirun Widad — 2401678]       | Pengumpulan Data & Evaluasi     |
| [Muhammad Alif Dhiyaumasrur — 2400723] | Segmentasi & Morfologi          |
| [Gian Nafiska Nugraha — 2405087]       | Kalibrasi Koin & Pengukuran     |
| [Bayu Aji Wahyu Utomo — 2401249]       | Integrasi, Laporan & Video Demo |

## Fitur & Metode Utama

- **Kalibrasi Referensi Otomatis**: Deteksi koin Rp 200 (diameter `25,00 ± 0,05 mm`, tebal `2,20 mm`) menggunakan `cv2.HoughCircles` dengan _fallback_ kontur Otsu.
- **Perbandingan 2 Metode Segmentasi**:
  1. **Otsu Grayscale**: _Gaussian Blur_ 5×5 + `THRESH_BINARY_INV + THRESH_OTSU`.
  2. **Otsu HSV Saturation**: Kanal _Saturation (S)_ + `THRESH_BINARY + THRESH_OTSU` (tahan terhadap bayangan).
- **Operasi Morfologi**: _Opening_ dan _Closing_ menggunakan elemen struktur elips 5×5 untuk membersihkan _noise_ dan lubang kecil.
- **Pengukuran Tahan Rotasi & Koreksi Paralaks**: Pengukuran dimensi memakai `cv2.minAreaRect` disertai faktor koreksi paralaks geometris (`0,875`) untuk mengompensasi ketinggian kubus (`25 mm`) terhadap bidang koin (`2,2 mm`).
- **Evaluasi & Visualisasi Otomatis**: Menghasilkan `results/metrics.csv`, citra beranotasi, grafik batang MAE, _scatter plot_ prediksi vs jangka sorong (kaliper), perbandingan _mask_, _confusion matrix_ OK/NG, dan analisis kasus gagal.

## Struktur Folder

```text
CV-UAS-KL09/
├── requirements.txt              # Dependensi Python
├── README.md                     # Dokumentasi proyek
├── src/
│   └── main.py                   # Entry point pipeline utama
├── dataset/
│   ├── raw/                      # Citra uji (normal, redup, bayangan, rotasi)
│   └── annotations/
│       └── ground_truth.csv      # Dimensi aktual hasil jangka sorong digital
├── results/
│   ├── metrics.csv               # Hasil pengukuran & metrik evaluasi per foto
│   ├── summary_report.txt        # Ringkasan MAE, error relatif, dan F1-score
│   └── images/                   # Citra beranotasi dan grafik eksperimen
├── report/
│   └── laporan.pdf               # Laporan akhir proyek
├── presentation/
│   └── presentasi.pdf            # Slide presentasi
└── demo/
    └── demo.mp4                  # Rekaman demonstrasi aplikasi
```

## Dataset & Ground Truth

Seluruh kubus diukur menggunakan jangka sorong digital (kaliper) sebelum pemotretan:

- **Kubus Baru (`K01`–`K03`, OK)**: Merah, Hijau, Biru — `25,00 × 25,00 mm`
- **Kubus Lama (`L01`–`L03`, NG)**: Merah, Hijau, Biru — `24,50 × 24,50 mm`
- **Referensi Skala**: Koin Rp 200 — diameter `25,00 mm`

## Instalasi & Cara Menjalankan

### 1. Clone repositori & install dependensi

```bash
git clone https://github.com/alfdmsr/CV-UAS-KL09.git
cd CV-UAS-KL09
pip install -r requirements.txt
```

### 2. Jalankan pipeline

Jalankan kedua metode sekaligus (menghasilkan citra beranotasi, `metrics.csv`, dan 5 grafik evaluasi):

```bash
python src/main.py --input dataset/raw --seg both --coin_mm 25.0
```

Atau jalankan satu metode saja:

```bash
python src/main.py --input dataset/raw --seg hsv --coin_mm 25.0
python src/main.py --input dataset/raw --seg otsu --coin_mm 25.0
```

### Argumen Opsional

| Argumen             | Default                                | Keterangan                                             |
| :------------------ | :------------------------------------- | :----------------------------------------------------- |
| `--input`           | `dataset/raw`                          | Folder berisi citra uji                                |
| `--gt`              | `dataset/annotations/ground_truth.csv` | Lokasi file _ground truth_                             |
| `--seg`             | `both`                                 | Metode segmentasi: `otsu`, `hsv`, atau `both`          |
| `--coin_mm`         | `25.0`                                 | Diameter koin referensi (mm)                           |
| `--parallax_factor` | `0.875`                                | Faktor koreksi paralaks (`1.0` untuk tanpa koreksi)    |
| `--tol`             | `0.35`                                 | Toleransi klasifikasi OK/NG terhadap nominal `25,0 mm` |

## Ringkasan Hasil Eksperimen (30 Citra Terkurasi)

| Metode             | Kondisi         | MAE Raw (mm) | MAE Terkoreksi (mm) | Error Relatif (%) |
| :----------------- | :-------------- | :----------: | :-----------------: | :---------------: |
| **HSV Saturation** | Normal          |     3,58     |      **0,73**       |       2,96%       |
| **HSV Saturation** | Redup           |     3,21     |      **0,82**       |       3,35%       |
| **HSV Saturation** | Bayangan        |     3,75     |      **0,57**       |       2,32%       |
| **HSV Saturation** | Rotasi          |     3,72     |      **0,24**       |       0,95%       |
| Otsu Grayscale     | Normal–Bayangan | 11,62–119,91 |     7,53–101,83     |   30,2%–411,5%    |

- **HSV Saturation** jauh lebih tangguh terhadap bayangan dan variasi pencahayaan dibanding Otsu Grayscale.
- **Koreksi paralaks** menekan MAE HSV lebih dari 80% (dari ~3,6 mm menjadi < 0,85 mm).
