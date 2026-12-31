# Perbandingan Algoritma Random Forest dan XGBoost untuk Prediksi Risiko Penyakit Diabetes Melitus dan Analisis Faktor Dominannya Berbasis Dashboard Streamlit

**Proyek Ujian Akhir Semester (UAS) — Mata Kuliah Analisis Big Data**
- **Disusun Oleh:** Ardian Pratama Dzaky Ramadhan (`231230061`)
- **Dosen Pengampu:** Ibu Putri Yuli Utami, S.Kom., M.Kom.
- **Program Studi:** Sistem Informasi — Fakultas Teknik dan Ilmu Komputer
- **Universitas:** Universitas Muhammadiyah Pontianak (`2026`)

---

## Daftar Berkas Utama Proyek
- `Laporan_UAS_Analisis_Big_Data_Ardian_Pratama_Dzaky_Ramadhan_231230061.docx` — Laporan lengkap Microsoft Word sesuai format Universitas Muhammadiyah Pontianak & instruksi UAS Dosen (Times New Roman 12 pt, Margin 4, 4, 3, 3 / 3, 3, 4, 4, Cover resmi UM Pontianak, Abstrak <= 250 kata, Kata Pengantar, Daftar Isi/Gambar/Tabel otomatis, Bab I–VI dengan 20 referensi IEEE, serta Lampiran 1–4 lengkap dengan kartu kode per sel).
- `Laporan_UAS_Analisis_Big_Data_Ardian_Pratama_Dzaky_Ramadhan_231230061.pdf` — Versi siap cetak PDF dari laporan lengkap.
- `analisis_diabetes.ipynb` — Notebook eksperimen Python per sel beserta judul, penjelasan metodologis tiap sel, tabel evaluasi, uji statistik McNemar, *Permutation Importance*, dan studi ablasi non-lab.
- `app.py` — Aplikasi dashboard interaktif berbasis **Streamlit** (5 Tab utama, mendukung mode 8 Fitur Lengkap & 6 Fitur Skrining Non-Lab, mode ambang F1-Optimal & Skrining Sensitif).
- `model.pkl` & `eval_data.pkl` — Artefak model terlatih (`11,81 MB`) dan paket evaluasi (`9,35 MB`).
- `dataset_diabetes_normalized.xlsx` — Dataset penelitian bersih (`96.128` baris) yang sudah dinormalisasi (`StandardScaler` & `OneHotEncoder`) dalam format Excel.
- `diabetes_prediction_dataset.csv` — Dataset mentah dari Kaggle (`100.000` baris).
- `requirements.txt` — Daftar pustaka Python untuk *deployment* ke **Streamlit Community Cloud**.

## Cara Menjalankan Dashboard Secara Lokal
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
