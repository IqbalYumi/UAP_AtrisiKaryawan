# Dossier Risiko Attrition Karyawan

Aplikasi web berbasis Flask untuk memprediksi probabilitas pengunduran diri (*attrition*) karyawan sekaligus membandingkan performa tiga model *gradient boosting* dan satu model gabungan *Log-Odds Blend*.

Proyek ini disusun untuk UAP Machine Learning dengan fokus analisis pada faktor **Ekonomi** (kompensasi dan penghasilan) sebagai penggerak utama, serta **Budaya Kerja** (kepuasan, lembur, keseimbangan kerja, dan stres) sebagai faktor pendukung.

## Pendekatan & Dataset

- **Dataset:** Kaggle Tabular Playground Series Desember 2026 (`playground-series-s6e12`).
- **Distribusi Asli (Tanpa Balancing):** Model dilatih dan dievaluasi tanpa SMOTE atau *undersampling* agar keluaran probabilitas tetap terkalibrasi sesuai rasio kejadian asli.
- **Validasi:** *5-Fold Cross-Validation* (*out-of-fold*).
- **Inferensi:** Mode CPU-only; seluruh 15 berkas bobot model dimuat sekali saat server dijalankan (`use_reloader=False`) agar ringan di memori.

## Fitur Utama Dashboard

Antarmuka (`templates/index.html`) dibagi menjadi lima bagian tanpa dependensi library grafik eksternal (visualisasi dibangun menggunakan SVG kustom):

| Bagian | Isi Utama |
| :--- | :--- |
| **I. Ikhtisar** | Ringkasan eksekutif, matriks populasi 100 karyawan, KPI utama, dan perbandingan peringkat ROC-AUC. |
| **II. Komparasi Model** | Profil tiap model, bobot *Log-Odds Blend*, tabel metrik (*mode* Umum / Teknis), simulasi 100 pasangan acak, kurva ROC interaktif dengan *crosshair*, serta grafik LogLoss dan Brier Score. |
| **III. Ambang Keputusan** | *Slider threshold*, 3 *preset* kebijakan (Tangkap Maksimal, Seimbang/F1, Minim Salah Alarm), *confusion matrix* interaktif, dan distribusi 4 hasil prediksi. |
| **IV. Faktor Penentu** | Diagram *lollipop* 15 fitur teratas per model, filter tema (Ekonomi, Budaya, Karier), penjelasan tiap kolom, dan porsi tema. |
| **V. Laboratorium Simulasi** | 3 skenario satu klik, pencarian kolom input, penanda kolom yang diubah, jarum risiko analog SVG, tingkat kesepakatan 3 model, catatan perbandingan profil terhadap rata-rata data, rekomendasi tindak lanjut, dan riwayat banding *What-If*. |

Tersedia pula *toggle* **Catatan Penjelas**, panel geser **Indeks Istilah**, serta pintasan `Ctrl+Enter` untuk menjalankan prediksi.

## Arsitektur Model & Feature Engineering

### Ensemble Model
- **LightGBM** (`lgb_fold0..4.txt`)
- **CatBoost** (`cat_fold0..4.cbm`)
- **XGBoost** (`xgb_fold0..4.json`)
- **Log-Odds Blend** — penggabungan logit dari ketiga model menggunakan bobot yang disimpan di `models/metadata.json` untuk menekan kesalahan probabilitas (LogLoss).

### Fitur Turunan (`transform_features` di `app.py`)
Pipeline *feature engineering* pada saat inferensi disamakan dengan tahap pelatihan:
- **Rasio Kompensasi:** `income_per_age`, `income_per_tenure`, `income_per_exp`.
- **Stagnasi Karier & Loyalitas:** `loyalty_ratio`, `years_before_current_role`, `role_stagnation_ratio`, `promo_stagnation_ratio`.
- **Indeks Kepuasan & Stres:** `overall_score_mean`, `overall_score_std`, `overall_score_min` (normalisasi 0–1), serta `stress_score_mean`.
- **Interaksi Beban Kerja:** `overtime_flag`, `overtime_x_distance`, `income_if_overtime`.
- **Perbandingan Gaji Kelompok:** `income_diff_*` dan `income_ratio_*` terhadap rata-rata data latih per grup (jabatan/departemen/level).
- **Encoding:** *frequency encoding* (`*_freq`) dan *target encoding* dari `te_maps`.

## Struktur Proyek

```text
UAP_AtrisiKaryawan/
├── app.py                  # Server Flask, feature engineering, dan inferensi ensemble
├── extract_models.py       # Ekstraktor 18 file artefak model dari arsip Google Drive
├── requirements.txt        # Daftar dependensi Python
├── .gitignore              # Mengabaikan .venv, cache Python, dan file .zip
├── models/
│   ├── lgb_fold0..4.txt    # 5 model LightGBM
│   ├── cat_fold0..4.cbm    # 5 model CatBoost
│   ├── xgb_fold0..4.json   # 5 model XGBoost
│   ├── metadata.json       # Konfigurasi kolom, bobot blend, ambang risiko, dan TE maps
│   ├── fe_artifacts.json   # Artefak skala, nilai default, kategori, dan rata-rata grup
│   └── dashboard_metrics.json  # Metrik OOF, kurva ROC, confusion matrix, dan Top-15 fitur
└── templates/
    └── index.html          # Antarmuka dashboard (HTML, CSS, JS, dan SVG kustom)
```

## Menjalankan Secara Lokal

Prasyarat: **Python 3.11** (atau lebih baru yang kompatibel dengan seluruh versi dependensi di `requirements.txt`).

```powershell
# 1. Clone repositori
git clone [https://github.com/IqbalYumi/UAP_AtrisiKaryawan.git](https://github.com/IqbalYumi/UAP_AtrisiKaryawan.git)
cd UAP_AtrisiKaryawan

# 2. Buat & aktifkan virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. (Opsional) Jika folder models/ belum terisi atau ingin memperbarui dari zip Drive:
# taruh file retrain_flask_v1-*.zip di root proyek, sesuaikan ZIP_PATH di extract_models.py bila perlu, lalu:
.\.venv\Scripts\python.exe extract_models.py

# 4. Jalankan server Flask
.\.venv\Scripts\python.exe app.py
```

Setelah server aktif, buka `http://127.0.0.1:5000` di browser.

## Endpoint API

| Method | Path | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/` | Menampilkan halaman utama dashboard. |
| `GET` | `/api/metrics` | Mengembalikan isi `dashboard_metrics.json` (beserta tag domain fitur Top-15). |
| `POST` | `/predict` | Menerima JSON/form berisi fitur mentah karyawan dan mengembalikan probabilitas tiap model, hasil *Log-Odds Blend*, kategori risiko (`Rendah`/`Sedang`/`Tinggi`), tingkat kesepakatan model, catatan profil, serta saran tindak lanjut. |

Kolom input yang tidak dikirim ke `/predict` otomatis diisi nilai tengah/default dari `models/fe_artifacts.json`.

## Metrik Evaluasi

Nilai metrik *out-of-fold* aktual (termasuk `roc_auc`, `pr_auc`, `log_loss`, `brier_score`, `mean_prob`, kurva ROC, dan tabel *threshold*) dimuat langsung dari `models/dashboard_metrics.json` serta dapat dilihat melalui dashboard atau endpoint `GET /api/metrics`.

- **ROC-AUC & PR-AUC** (lebih tinggi lebih baik): kualitas pemeringkatan risiko.
- **LogLoss & Brier Score** (lebih rendah lebih baik): akurasi dan kalibrasi probabilitas.

## Penulis

**Iqbal Alfathi Bagarib** (`@IqbalYumi`)  
Teknik Informatika (Peminatan Data Science) — Universitas Muhammadiyah Malang
