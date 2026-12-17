# PROYEK UAS SPK - K-MEANS

## Pengelompokan Karakteristik Akademik Siswa Menggunakan Metode K-Means

### Deskripsi Proyek
Proyek ini menerapkan algoritma K-Means untuk mengelompokkan karakteristik akademik siswa berdasarkan kebiasaan belajar, jumlah kegagalan kelas, jumlah ketidakhadiran, dan nilai akademik.

### Dataset
Dataset yang digunakan adalah **Student Performance** dari UCI Machine Learning Repository.

Sumber: https://archive.ics.uci.edu/dataset/320/student-performance

Jumlah data: 395 siswa.

Atribut yang digunakan:
- `studytime`
- `failures`
- `absences`
- `G1`
- `G2`

### Metode
Algoritma yang digunakan adalah K-Means dengan jumlah cluster sebanyak 5. Penentuan jumlah cluster dilakukan menggunakan Elbow Method.

### Teknologi
- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

### Isi Repository
- `TUGAS SPK LILIS.ipynb` – Notebook pengolahan data dan implementasi K-Means.
- `app.py` – Source code aplikasi Streamlit.
- `model_kmeans.pkl` – Model hasil clustering.
- `parameter_standardisasi.pkl` – Parameter standardisasi data.

### Menjalankan Aplikasi
Pastikan seluruh file repository telah diunduh dalam satu folder. Instal library yang diperlukan, kemudian jalankan perintah:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn joblib openpyxl
```

Jalankan aplikasi menggunakan:

```bash
streamlit run app.py
```

### Tujuan
Proyek ini bertujuan menghasilkan pengelompokan karakteristik akademik siswa berdasarkan kemiripan atribut yang digunakan sebagai bahan analisis data pendidikan.
