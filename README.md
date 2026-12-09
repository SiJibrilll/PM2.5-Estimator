# Aeris — PM2.5 Estimator
Starter deployment UAS Praktikum Penambangan Data. Nama Aeris adalah usulan, bebas diubah.

## Setup di Windows (PowerShell)
Ekstrak ZIP, buka terminal di folder ini. Gunakan Python 3.11 atau 3.12.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Siapkan model (pilih salah satu)
**A — Direkomendasikan: ekspor model asli notebook.** Jalankan semua cell notebook UTS, lalu cell tambahan pada `UTS_PPD_export.ipynb` (atau salin `export_from_notebook.py` ke cell terakhir notebook asli). Pindahkan kedua file hasil ekspor ke folder `artifacts/` di project ini. Samakan versi scikit-learn dengan versi yang dicetak cell, misalnya `python -m pip install scikit-learn==VERSI_ASLI` (ganti dengan angka versi sebenarnya). Gunakan interpreter venv yang sama.

**B — Alternatif: reproduksi model terpilih.** Jalankan perintah berikut; script akan membaca URL asli dalam notebook.

```powershell
.\.venv\Scripts\python.exe train.py
```

Jika URL gagal, unduh CSV asli kelompok dan simpan di folder project, lalu jalankan:

```powershell
.\.venv\Scripts\python.exe train.py --csv "PRSA_data_2010.1.1-2014.12.31.csv"
```

Script melatih Linear Regression pada 2010–2012, memeriksa jumlah baris dan kesesuaian metrik validation/test terhadap output notebook, dan mengekspor model. Tidak menggunakan test untuk training. Dataset asli UCI: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data (Chen, S., 2015, DOI 10.24432/C5JS49, CC BY 4.0).

## Jalankan web

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka http://localhost:8501 jika browser tidak otomatis terbuka. Untuk menghentikan, tekan Ctrl+C. Di Linux/macOS gunakan `python3 -m venv .venv` dan `.venv/bin/python` menggantikan path Python di atas.

## Uji sebelum presentasi

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

- Estimasi: gunakan nilai default (baris historis train). Klik estimasi, cek satuan µg/m³ dan 17 fitur.
- Uji historis: pilih tanggal 2014, bandingkan aktual dan estimasi, unduh CSV.
- Coba ubah PM2.5 satu jam sebelumnya, lihat perubahan output.
- Pastikan file joblib dan CSV tersedia. Jangan mengunggah model joblib tidak tepercaya.
- Jika ingin hosting, masukkan project dan kedua artefak ke repo GitHub yang diizinkan kelompok, pin versi scikit-learn yang sama dengan artefak di requirements.txt, lalu gunakan Streamlit Community Cloud atau hosting Python lain dengan entry point app.py. Hosting publik bukan syarat eksplisit pada soal; localhost juga menjalankan web, konfirmasi ketentuan dosen bila perlu.

## Rancangan presentasi 10 menit
1. Masalah dan tujuan (1 menit): estimasi PM2.5 per jam pada Beijing.
2. Model yang di-deploy (1 menit): Linear Regression, 17 fitur, R² test 0,948, RMSE test 21,200. Jangan sebut R² sebagai accuracy.
3. Arsitektur deployment (2 menit): notebook → joblib → Streamlit → validasi dan preprocessing → predict → hasil.
4. Demo (4 menit): input manual, hasil estimasi, ubah lag 1, replay 2014.
5. Pengujian dan batasan (2 menit): kecocokan preprocessing, kebutuhan lag aktual, bukan real-time dan belum valid di lokasi lain.

## Struktur
- `app.py`: antarmuka Streamlit.
- `model_utils.py`: schema 17 fitur, validasi, inferensi.
- `train.py`: alternatif reproduksi model.
- `export_from_notebook.py`: cell ekspor dari model asli.
- `UTS_PPD_export.ipynb`: notebook asli + cell ekspor.
- `artifacts/`: tempat model dan test CSV.
- `test_model_utils.py`: pengujian preprocessing/inferensi dengan data sintetis.

## Status verifikasi
Tiga unit test lulus pada lingkungan pembuat starter, syntax check lulus. Dataset tidak tersedia di lingkungan tersebut, sehingga file model asli belum terlatih/diekspor dan web Streamlit belum diuji langsung. Jalankan langkah setup dan demo di perangkat kelompok sebelum pengumpulan. Nilai evaluasi dalam UI berasal dari output notebook UTS. Tidak ada integrasi sensor/API real-time. Nilai negatif dari regresi ditampilkan dengan peringatan, bukan diklaim sebagai konsentrasi fisik.
