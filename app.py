
# Library untuk tampilan aplikasi, pengolahan data, perhitungan numerik, dan pemuatan model.
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# =====================================================
# 1. MEMUAT MODEL DAN PARAMETER STANDARDISASI
# =====================================================

# Memuat model K-Means dan parameter standardisasi yang telah disimpan dari notebook.
model = joblib.load("model_kmeans.pkl")
parameter = joblib.load("parameter_standardisasi.pkl")

# Mengambil daftar fitur dan centroid akhir yang digunakan untuk proses klasterisasi.
fitur = model["fitur"]
centroid = np.asarray(model["centroid"], dtype=float)

# Mengambil parameter mean dan standar deviasi sesuai urutan fitur model.
def ambil_parameter(nilai, nama_fitur):
    """Mengambil parameter sesuai urutan fitur."""
    if isinstance(nilai, dict):
        return np.array([nilai[f] for f in nama_fitur], dtype=float)

    if isinstance(nilai, pd.Series):
        return nilai.reindex(nama_fitur).to_numpy(dtype=float)

    return np.asarray(nilai, dtype=float).reshape(-1)

# Mengambil mean dan standar deviasi dari data pelatihan agar standardisasi data baru konsisten.
mean = ambil_parameter(parameter["mean"], fitur)
std = ambil_parameter(parameter["std"], fitur)

# Memastikan jumlah parameter standardisasi sesuai dengan jumlah fitur.
if len(mean) != len(fitur) or len(std) != len(fitur):
    st.error("Jumlah parameter standardisasi tidak sesuai dengan fitur model.")
    st.stop()

# Memastikan tidak ada standar deviasi nol yang dapat menyebabkan pembagian dengan nol.
if np.any(std == 0):
    st.error("Terdapat standar deviasi bernilai nol.")
    st.stop()


# =====================================================
# 2. KONFIGURASI HALAMAN
# =====================================================

# Mengatur judul halaman, ikon, tata letak, dan kondisi awal sidebar aplikasi.
st.set_page_config(
    page_title="Student Performance Clustering",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 3. CUSTOM CSS
# =====================================================

# Mengatur desain aplikasi menggunakan CSS, seperti warna, sidebar, header, tombol, dan kartu hasil.
st.markdown("""
<style>
    .stApp {
        background-color: #fff9fc;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #713b55, #512b42);
    }

    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .sidebar-title {
        text-align: center;
        padding: 20px 5px;
    }

    .sidebar-title h1 {
        font-size: 28px;
        color: white;
        margin-bottom: 5px;
    }

    .sidebar-title p {
        font-size: 14px;
        color: #f5dce8;
    }

    .main-header {
        background: linear-gradient(110deg, #713b55, #a65c7d);
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .main-header h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 10px;
    }

    .main-header p {
        color: #fcecf3;
        font-size: 16px;
    }

    .result-card {
        background: linear-gradient(120deg, #fbe5ef, #fff2f8);
        border: 1px solid #edc5d8;
        border-radius: 20px;
        padding: 40px 20px;
        text-align: center;
        margin: 20px 0;
    }

    .result-card .result-label {
        color: #80546a;
        font-size: 18px;
    }

    .result-card .result-cluster {
        color: #a13e6b;
        font-size: 42px;
        font-weight: bold;
        margin: 15px 0;
    }

    .result-card .result-description {
        color: #80546a;
        font-size: 15px;
    }

    .section-title {
        color: #713b55;
        font-weight: 700;
    }

    div.stButton > button {
        background-color: #713b55;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 25px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #a65c7d;
        color: white;
        border: none;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #f0dce6;
        padding: 18px;
        border-radius: 14px;
    }

    .footer {
        text-align: center;
        color: #98798a;
        padding: 25px 0 10px 0;
        font-size: 14px;
    }

    hr {
        border-color: #ead9e2;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SIDEBAR NAVIGASI
# =====================================================

# Membuat menu navigasi pada sidebar untuk berpindah halaman.
with st.sidebar:
    st.markdown("""
    <div class="sidebar-title">
        <h1>🎓 STUDENT</h1>
        <p>PERFORMANCE CLUSTERING</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Navigasi")

    halaman = st.radio(
        "Pilih halaman",
        [
            "Dashboard",
            "Prediksi Clustering",
            "Informasi Cluster",
            "Evaluasi Model"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("""
    <p style="font-size:13px; color:#f5dce8;">
        K-Means Clustering<br>
        Dataset: Student Performance
    </p>
    """, unsafe_allow_html=True)


# =====================================================
# 5. HEADER
# =====================================================

# Fungsi untuk menampilkan header aplikasi pada setiap halaman.
def tampilkan_header():
    st.markdown("""
    <div class="main-header">
        <h1>🎓 Student Performance Clustering</h1>
        <p>
            Sistem Klasterisasi Karakteristik Akademik Siswa
            Menggunakan Metode K-Means
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 6. HALAMAN DASHBOARD
# =====================================================

# HALAMAN DASHBOARD: menampilkan ringkasan metode, jumlah cluster, dan fitur yang digunakan.
if halaman == "Dashboard":

    tampilkan_header()

    st.markdown("## 📊 Dashboard")

    st.write(
        "Aplikasi ini digunakan untuk mengelompokkan siswa "
        "berdasarkan karakteristik akademik menggunakan algoritma K-Means."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Metode", "K-Means")

    with col2:
        st.metric("Jumlah Cluster", model["jumlah_cluster"])

    with col3:
        st.metric("Jumlah Fitur", len(fitur))

    st.divider()

    st.markdown("## 📌 Fitur yang Digunakan")

    data_fitur = pd.DataFrame({
        "Atribut": [
            "Study Time",
            "Failures",
            "Absences",
            "G1",
            "G2"
        ],
        "Keterangan": [
            "Waktu belajar siswa",
            "Jumlah kegagalan kelas sebelumnya",
            "Jumlah ketidakhadiran siswa",
            "Nilai periode pertama",
            "Nilai periode kedua"
        ]
    })

    st.dataframe(data_fitur, use_container_width=True, hide_index=True)

    st.info(
        "Silakan pilih menu Prediksi Clustering pada sidebar "
        "untuk mengelompokkan data siswa baru."
    )


# =====================================================
# 7. HALAMAN PREDIKSI CLUSTERING
# =====================================================

# HALAMAN PREDIKSI: menerima input data siswa baru dan menentukan cluster berdasarkan model K-Means.
elif halaman == "Prediksi Clustering":

    tampilkan_header()

    st.markdown("## 📝 Input Data Siswa")

    st.write(
        "Masukkan karakteristik akademik siswa untuk mengetahui "
        "kelompok cluster berdasarkan model K-Means."
    )

    col1, col2 = st.columns(2)

    with col1:
        studytime = st.number_input(
            "Study Time (1–4)",
            min_value=1,
            max_value=4,
            value=2,
            help="Waktu belajar mingguan siswa."
        )

        failures = st.number_input(
            "Failures (0–3)",
            min_value=0,
            max_value=3,
            value=0,
            help="Jumlah kegagalan kelas sebelumnya."
        )

        absences = st.number_input(
            "Absences",
            min_value=0,
            max_value=75,
            value=5,
            help="Jumlah ketidakhadiran siswa."
        )

    with col2:
        g1 = st.number_input(
            "Nilai G1",
            min_value=0,
            max_value=20,
            value=10
        )

        g2 = st.number_input(
            "Nilai G2",
            min_value=0,
            max_value=20,
            value=10
        )

    st.write("")

    if st.button("🔎 Proses Klasterisasi", type="primary"):

        # Menyusun lima nilai input siswa baru sesuai urutan fitur model.
        # Data siswa baru
        data_baru = np.array([[
            studytime,
            failures,
            absences,
            g1,
            g2
        ]], dtype=float)

        # Menstandarkan data baru menggunakan mean dan standar deviasi dari data pelatihan.
        # Standardisasi Z-Score
        data_standar = (data_baru - mean) / std

        # Menghitung jarak data baru terhadap seluruh centroid cluster.
        # Menghitung jarak Euclidean
        jarak = np.linalg.norm(
            centroid - data_standar,
            axis=1
        )

        # Memilih cluster dengan jarak Euclidean paling kecil.
        # Menentukan cluster terdekat
        hasil_cluster = int(np.argmin(jarak) + 1)

        # Menyimpan hasil agar tetap tampil ketika Streamlit melakukan pemuatan ulang.
        # Menyimpan hasil ke session state
        st.session_state["hasil_cluster"] = hasil_cluster
        st.session_state["data_baru"] = data_baru
        st.session_state["jarak"] = jarak

    # Menampilkan hasil apabila proses klasterisasi sudah dijalankan.
    # Menampilkan hasil jika sudah diproses
    if "hasil_cluster" in st.session_state:

        hasil_cluster = st.session_state["hasil_cluster"]
        data_baru = st.session_state["data_baru"]
        jarak = st.session_state["jarak"]

        st.divider()

        st.markdown("## 📊 Hasil Klasterisasi")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Hasil Pengelompokan Siswa</div>
            <div class="result-cluster">Cluster {hasil_cluster}</div>
            <div class="result-description">
                Cluster dengan jarak Euclidean paling kecil
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("## 📋 Data Siswa yang Dimasukkan")

        tabel_input = pd.DataFrame(
            data_baru,
            columns=fitur
        )

        st.dataframe(
            tabel_input,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("## 📐 Perhitungan Jarak Euclidean")

        tabel_jarak = pd.DataFrame({
            "Cluster": [
                f"Cluster {i+1}" for i in range(len(jarak))
            ],
            "Jarak Euclidean": jarak
        })

        tabel_jarak = tabel_jarak.sort_values(
            by="Jarak Euclidean"
        ).reset_index(drop=True)

        tabel_jarak["Keterangan"] = [
            "Cluster Terpilih" if i == 0 else ""
            for i in range(len(tabel_jarak))
        ]

        st.dataframe(
            tabel_jarak.style.format({
                "Jarak Euclidean": "{:.6f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            f"Siswa masuk ke Cluster {hasil_cluster} karena "
            "memiliki jarak Euclidean paling kecil terhadap "
            "centroid dibandingkan cluster lainnya."
        )


# =====================================================
# 8. HALAMAN INFORMASI CLUSTER
# =====================================================

# HALAMAN INFORMASI CLUSTER: menampilkan nilai centroid akhir setiap cluster.
elif halaman == "Informasi Cluster":

    tampilkan_header()

    st.markdown("## 📚 Informasi Cluster")

    st.write(
        "Model K-Means membagi data siswa menjadi lima kelompok "
        "berdasarkan kemiripan karakteristik akademiknya."
    )

    for i in range(model["jumlah_cluster"]):
        with st.expander(f"Cluster {i+1}"):
            st.write(f"Centroid Cluster {i+1}:")
            tabel_centroid = pd.DataFrame({
                "Atribut": fitur,
                "Nilai Centroid": centroid[i]
            })
            st.dataframe(
                tabel_centroid,
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# 9. HALAMAN EVALUASI MODEL
# =====================================================

# HALAMAN EVALUASI MODEL: menampilkan hasil evaluasi dan informasi model.
elif halaman == "Evaluasi Model":

    tampilkan_header()

    st.markdown("## 📈 Evaluasi Model")

    st.write(
        "Berikut merupakan hasil evaluasi model K-Means "
        "berdasarkan proses pengujian pada notebook."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        # Menampilkan nilai Silhouette Score yang telah dihitung pada notebook.
        # Nilai ini ditampilkan sebagai informasi dan tidak dihitung ulang di aplikasi.
        st.metric("Silhouette Score", "0.291385")

    st.divider()

    st.markdown("### Informasi Model")

    st.write(f"Jumlah cluster: {model['jumlah_cluster']}")
    st.write(f"Jumlah iterasi: {model['jumlah_iterasi']}")
    st.write(f"WCSS: {model['wcss']:.6f}")

    st.caption(
        "Silhouette Score menunjukkan kualitas pemisahan cluster. "
        "Nilai ini perlu diinterpretasikan secara hati-hati karena "
        "pemisahan antarcluster masih relatif lemah."
    )


# =====================================================
# 10. FOOTER
# =====================================================

# Menampilkan footer atau identitas aplikasi pada bagian paling bawah halaman.
st.markdown("""
<div class="footer">
    Student Performance Clustering | Metode K-Means
</div>
""", unsafe_allow_html=True)
