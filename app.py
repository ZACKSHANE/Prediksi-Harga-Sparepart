
import streamlit as st
import joblib
import pandas as pd

# ==============================
# KONFIGURASI APLIKASI
# ==============================

st.set_page_config(
    page_title="Prediksi Harga Sparepart PC",
    page_icon="💻",
    layout="wide"
)

# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_model():
    return joblib.load("model_sparepart.pkl")


try:
    bundle = load_model()

    models = bundle["models"]
    features = bundle["features"]
    numeric_features = bundle["numeric_features"]
    categorical_features = bundle["categorical_features"]

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# ==============================
# HEADER
# ==============================

st.title("💻 Prediksi Harga Sparepart Komputer")

st.write(
    "Aplikasi Machine Learning untuk memperkirakan "
    "harga sparepart komputer berdasarkan spesifikasi."
)

st.divider()


# ==============================
# PILIH KATEGORI
# ==============================

kategori_list = list(models.keys())

kategori = st.selectbox(
    "Pilih Kategori Sparepart",
    kategori_list
)

data_model = models[kategori]
model = data_model["model"]

st.subheader(
    f"Input Spesifikasi: {kategori.replace('-', ' ').title()}"
)


# ==============================
# MENENTUKAN FITUR MODEL
# ==============================

# Mengambil fitur langsung dari model apabila tersedia
if hasattr(model, "feature_names_in_"):

    fitur = list(model.feature_names_in_)

else:

    fitur = list(features[kategori])


# ==============================
# INPUT FITUR
# ==============================

data_input = {}

col1, col2 = st.columns(2)

for i, nama_fitur in enumerate(fitur):

    kolom = col1 if i % 2 == 0 else col2

    with kolom:

        # Input angka
        if nama_fitur in numeric_features.get(kategori, []):

            data_input[nama_fitur] = st.number_input(
                nama_fitur.replace("_", " ").title(),
                value=0.0,
                min_value=0.0,
                format="%.2f",
                key=f"{kategori}_{nama_fitur}"
            )

        # Input teks
        else:

            data_input[nama_fitur] = st.text_input(
                nama_fitur.replace("_", " ").title(),
                key=f"{kategori}_{nama_fitur}"
            )


st.divider()


# ==============================
# INFORMASI MODEL
# ==============================

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Algoritma Terbaik",
        data_model["algorithm"]
    )

with col2:

    st.metric(
        "CV RMSE",
        f'{data_model["cv_rmse"]:.4f}'
    )


# ==============================
# PREDIKSI HARGA
# ==============================

if st.button(
    "🔍 Prediksi Harga",
    type="primary",
    use_container_width=True
):

    try:

        # Membuat DataFrame dari input
        input_df = pd.DataFrame([data_input])

        # Memastikan semua fitur tersedia
        for nama_fitur in fitur:

            if nama_fitur not in input_df.columns:

                if nama_fitur in numeric_features.get(kategori, []):

                    input_df[nama_fitur] = 0.0

                else:

                    input_df[nama_fitur] = ""

        # Mengatur urutan fitur
        input_df = input_df[fitur]

        # Melakukan prediksi
        hasil = model.predict(input_df)[0]

        # Menampilkan hasil
        st.success("Prediksi berhasil dilakukan!")

        st.subheader("Hasil Prediksi Harga")

        st.markdown(
            f"""
            <div style="
                background-color:#e8f5e9;
                padding:25px;
                border-radius:12px;
                text-align:center;
                color:#1b5e20;
            ">
                <h3>Estimasi Harga</h3>
                <h1>€ {hasil:,.2f}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "Hasil merupakan estimasi berdasarkan model Machine Learning."
        )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat prediksi: {e}"
        )


# ==============================
# INFORMASI TAMBAHAN
# ==============================

with st.expander("Informasi Model"):

    st.write("Kategori:", kategori)

    st.write("Algoritma:", data_model["algorithm"])

    st.write("Jumlah fitur:", len(fitur))

    st.write("Daftar fitur model:", fitur)

    st.write("Mata uang:", bundle.get("currency", "EUR"))
