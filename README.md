# Implementasi Adaptive Weight Learning-Based Multitask Deep Learning untuk Peningkatan Estimasi Tekanan Darah Berbasis Sinyal Elektrokardiogram

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Framework](https://img.shields.io/badge/framework-PyTorch-orange)
![GUI](https://img.shields.io/badge/GUI-PySide6%20%2B%20PyQtGraph-teal)
![License](https://img.shields.io/badge/license-MIT-green)

> **Skripsi S1 — Program Studi Teknik Komputer, Fakultas Ilmu Komputer, Universitas Brawijaya (2026)**  
> **Penulis:** Muhammad Djaky Hafiz Aris Saputra (NIM: `235150307111013`)  
> **Dosen Pembimbing:** Edita Rosana Widasari, S.T., M.T., M.Eng., Ph.D.

---

## Panduan Navigasi untuk Pembaca & Penguji Skripsi (Lampiran A)

Repositori ini merupakan lampiran resmi kode sumber, hasil ekstraksi 25 fitur statistik lengkap, serta data pengujian empiris dari laporan skripsi. Berikut peta cepat lokasi berkas berdasarkan bab pada laporan:

| Bagian pada Laporan Skripsi | Apa yang Bisa Dilihat | Lokasi Berkas di Repositori |
| :--- | :--- | :--- |
| **Bab 5 (`5.2.2.1`, Tabel 5.2)** | Kode akuisisi Bluetooth Shimmer3 (`ADS1292R 24-bit`), konversi mV, dan *Polyphase Resampling* (`125,548 → 125,0 Hz`) | [`src/gui/desktop_app.py`](src/gui/desktop_app.py) |
| **Bab 5 (`5.2.2.2`, Tabel 5.3)** | Kode *IIR Notch Filter* (`50 Hz, Q=30`), *Butterworth Bandpass* (`0,5–40 Hz`), dan *Min-Max Normalization* `[0, 1]` | [`src/preprocessing/filters.py`](src/preprocessing/filters.py) & [`src/preprocessing/normalization.py`](src/preprocessing/normalization.py) |
| **Bab 5 (`5.2.2.3`, Tabel 5.4)** | Kode arsitektur `ECGMultiTaskBiLSTM`, `FeatureProjector`, dan `GatedFeatureFusion` | [`src/models/bilstm.py`](src/models/bilstm.py) |
| **Bab 5 (`5.2.2.3`, Tabel 5.5 & Lampiran A)** | Kode ekstraksi **25 fitur statistik non-fidusial** + **tabel lengkap seluruh 25 nilai fitur pada 90 jendela pengujian** | [`src/features/statistical.py`](src/features/statistical.py), [`hasil_pengujian/LAMPIRAN_25_FITUR_STATISTIK.md`](hasil_pengujian/LAMPIRAN_25_FITUR_STATISTIK.md), & [`hasil_pengujian/ekstraksi_25_fitur_statistik_90_jendela.csv`](hasil_pengujian/ekstraksi_25_fitur_statistik_90_jendela.csv) |
| **Bab 5 (`5.2.2.3`, Tabel 5.6)** | Hasil evaluasi performa keseluruhan model terlatih (`final_model_full.pt`) pada data uji *offline* ($N = 26.133$ jendela) | [`hasil_pengujian/evaluasi_offline_model.json`](hasil_pengujian/evaluasi_offline_model.json) |
| **Bab 5 (`5.2.2.4`, Tabel 5.7 & Gambar 5.12)** | Kode fungsi kerugian `AdaptiveMultiTaskLoss` (AWL Algoritma 1 Fan et al., 2021 + penalti fisiologis MAP) dan riwayat pelatihan 150 *epoch* | [`src/models/loss.py`](src/models/loss.py) & [`hasil_pengujian/riwayat_pelatihan_150_epoch.json`](hasil_pengujian/riwayat_pelatihan_150_epoch.json) |
| **Bab 5 (`5.2.2.5`, Tabel 5.8 & Gambar 5.13)** | Kode inferensi *real-time*, filter osiloskop kausal (`lfilter`), Kalibrasi Satu Titik Manset ($t_0$), dan antarmuka GUI PySide6 | [`src/gui/desktop_app.py`](src/gui/desktop_app.py) & [`src/inference/predictor.py`](src/inference/predictor.py) |
| **Bab 6 (Pengujian Empiris, $N = 90$ Jendela)** | Rekaman sinyal ECG mentah vs terfilter, hasil prediksi tanpa vs dengan kalibrasi, latensi per jendela, serta rekap evaluasi 5 subjek (15 sesi) | [`hasil_pengujian/`](hasil_pengujian/) (`Subjek_1/`–`Subjek_5/` & [`rekap_evaluasi_tekanan_darah.csv`](hasil_pengujian/rekap_evaluasi_tekanan_darah.csv)) |

---

## Arsitektur Sistem & Model Final

```text
Shimmer3 ECG Lead II (TI ADS1292R 24-bit, native ~125,548 Hz)
                         │
                         ▼
   Polyphase Rational Resampling (resample_poly → 125,0 Hz)
                         │
                         ▼
   Rolling Ring Buffer 10 Detik (1.250 sampel @ 125,0 Hz)
                         │
                         ▼
   Prapemrosesan Zero-Phase (filtfilt):
   IIR Notch 50 Hz (Q=30) → Butterworth Bandpass 0,5–40 Hz → Min-Max [0, 1]
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
 Spatial-Temporal Patching     Ekstraksi 25 Fitur Statistik
   [B, 50, 25] (patch=25)      (13 SBP, 12 DBP, 25 MAP)
          │                             │
          ▼                             ▼
  2-Layer BiLSTM Encoder        FeatureProjector (MLP)
  (hidden=256/arah → 512)            (→ 64-dim)
          └──────────────┬──────────────┘
                         ▼
         GatedFeatureFusion (Sigmoid Gate → 576-dim)
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
      [Head SBP]     [Head DBP]     [Head MAP]   (576 → 512 → 256 → 1)
                         │                        Dilatih: Smooth L1 + AWL + λ_phys
                         ▼
   Kalibrasi Satu Titik Manset di t0 (IEEE Std 1708a-2019, OMRON HEM-7130)
   SBP_cal = SBP_raw + ΔSBP  |  DBP_cal = DBP_raw + ΔDBP   [O(1), < 0,01 ms]
                         │
                         ▼
   GUI Desktop PySide6 (Osiloskop Dual-Trace 29,4 FPS, AHA/ACC, Ekspor CSV/JSON)
```

---

## Ringkasan Hasil Pengujian Utama (Bab 6 — $N = 90$ Jendela, 5 Subjek × 3 Sesi)

| Metrik Evaluasi | SBP (Terkalibrasi 1-Titik) | DBP (Terkalibrasi 1-Titik) | Tanpa Kalibrasi (*Pure AI*) |
| :--- | :---: | :---: | :---: |
| **MAPE (Akurasi = 100% − MAPE)** | **2,51% (97,49%)** | **1,59% (98,41%)** | 15,25% / 13,28% |
| **MAE** | **2,67 mmHg** *(membaik 82,5%)* | **1,14 mmHg** *(membaik 87,6%)* | 15,24 / 9,17 mmHg |
| **RMSE** | **3,99 mmHg** | **1,64 mmHg** | — |
| **ME ± STD** | **−0,11 ± 4,01 mmHg** | **+0,05 ± 1,65 mmHg** | +14,47 ± 9,72 / −3,62 ± 9,96 |
| **Standar AAMI/ISO 81060-2** | **LULUS** | **LULUS** | Tidak |
| **Standar BHS** | **Grade A** (`83,3% / 96,7% / 100%`) | **Grade A** (`98,9% / 100% / 100%`) | Grade D / Grade D |
| **Latensi Inferensi & GUI** | **5,32 ± 6,42 ms** (stabil **3,5–3,8 ms**, target `< 100 ms`) | **29,4 FPS** (*Zero Buffer Congestion*) | — |

---

## Cara Menjalankan Proyek

### 1. Instalasi Lingkungan
```bash
git clone https://github.com/djakyharis/ecg-bp-estimation.git
cd ecg-bp-estimation

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi GUI *Desktop Real-Time*
```bash
python src/gui/desktop_app.py
```

### 3. Pelatihan Model *Offline* (Dataset Kachuee et al.)
Dataset latih (*Cuff-Less Blood Pressure Estimation Dataset*, 12 partisi `.mat` @ `125 Hz`) bersumber dari PhysioNet MIMIC-II dan tersedia secara publik melalui:
- **UCI Machine Learning Repository:** https://archive.ics.uci.edu/dataset/340/cuff+less+blood+pressure+estimation
- **Kaggle Mirror:** https://www.kaggle.com/datasets/mkachuee/BloodPressureDataset

```bash
python src/train.py --parts all --epochs 150 --batch-size 128 --optimizer adamw --lr 0.001 --device cuda --amp
```

### 4. Menjalankan *Unit Tests*
```bash
pytest tests/ -v
```

---

## Struktur Repositori

```text
ecg-bp-estimation/
├── src/
│   ├── config.py                      # Konfigurasi parameter filter, model, dan jalur berkas
│   ├── train.py                       # Skrip pelatihan offline (AdamW, AMP, 150 epoch)
│   ├── preprocessing/
│   │   ├── filters.py                 # IIR Notch 50 Hz & Butterworth Bandpass 0,5–40 Hz
│   │   ├── normalization.py           # Min-Max Normalization [0, 1]
│   │   └── pipeline.py                # Pipeline prapemrosesan sinyal ECG
│   ├── features/
│   │   └── statistical.py             # Ekstraksi 25 fitur statistik non-fidusial & StandardScaler
│   ├── models/
│   │   ├── bilstm.py                  # ECGMultiTaskBiLSTM, FeatureProjector, GatedFeatureFusion
│   │   └── loss.py                    # AdaptiveMultiTaskLoss (AWL Algoritma 1 + penalti MAP)
│   ├── inference/
│   │   └── predictor.py               # Wrapper inferensi real-time & pengukuran latensi (ms)
│   └── gui/
│       └── desktop_app.py             # Aplikasi GUI Desktop PySide6 + Shimmer3 Bluetooth + Kalibrasi t0
├── hasil_pengujian/
│   ├── ekstraksi_25_fitur_statistik_90_jendela.csv  # Lampiran lengkap 25 fitur statistik (90 jendela)
│   ├── evaluasi_offline_model.json                  # Evaluasi model offline pada 26.133 jendela uji (Tabel 5.6)
│   ├── riwayat_pelatihan_150_epoch.json             # Riwayat loss & dinamika bobot AWL 150 epoch (Gambar 5.12)
│   ├── rekap_evaluasi_tekanan_darah.csv             # Rekap evaluasi 15 sesi / 90 jendela
│   ├── tabel_kesesuaian_sinyal_ecg_rm1.csv          # Rekap amplitudo sinyal ECG Lead II
│   └── Subjek_1/ ... Subjek_5/                      # Log mentah & evaluasi per sesi (CSV/JSON)
├── tests/                             # Unit tests pemrosesan sinyal & model
└── requirements.txt                   # Daftar dependensi Python
```

---

## Referensi Utama

- Fan, X., Wang, H., Zhao, Y., Li, Y. dan Tsui, K.L., 2021. An adaptive weight learning-based multitask deep network for continuous blood pressure estimation using electrocardiogram signals. *Sensors*, 21(5), p.1595. https://doi.org/10.3390/s21051595
- Kachuee, M., Kiani, M.M., Mohammadzade, H. dan Shabany, M., 2017. Cuffless blood pressure estimation algorithms for continuous health-care monitoring. *IEEE Transactions on Biomedical Engineering*, 64(4), pp.859–869.
- IEEE Standards Association, 2019. *IEEE Standard for wearable, cuffless blood pressure monitors - Amendment 1* (IEEE Std 1708a-2019). New York: IEEE.
- Takahashi, H., Yoshika, M. dan Yokoi, T., 2015. Validation of three automatic devices for the self-measurement of blood pressure according to the European Society of Hypertension International Protocol revision 2010: the Omron HEM-7130, HEM-7320F, and HEM-7500F. *Blood Pressure Monitoring*, 20(2), pp.92–97.

---

## Lisensi

Kode sumber dirilis di bawah [MIT License](LICENSE). Dataset *Cuff-Less Blood Pressure Estimation* mengikuti lisensi sumber aslinya ([UCI ML Repository](https://archive.ics.uci.edu/dataset/340/cuff+less+blood+pressure+estimation)).
