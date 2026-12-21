import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(page_title="Prediksi Pertandingan Bola", page_icon="⚽", layout="centered")

# ---------- Konstanta ----------
MODEL_PATH = "model_bola.pkl"
STATS_PATH = "team_stats.csv"
KOMPETISI = ["Premier League", "La Liga", "Bundesliga", "Champions League"]
INFO = {"Algoritma": "Logistic Regression (dalam pipeline scaling dan one-hot)",
        "Data": "16.795 pertandingan Premier League, La Liga, Bundesliga, dan Champions League (2012-2026)",
        "Sumber data": "openfootball (domain publik, GitHub)",
        "Fitur": "Rating Elo kedua tim, performa 5 laga terakhir (poin, gol, kebobolan), dan kompetisi",
        "Data latih / uji": "14.285 laga (sampai musim 2023/24) / 2.510 laga (musim 2024/25 dan 2025/26)",
        "Akurasi data uji": "51,8% (menebak selalu menang kandang hanya 44,4%)",
        "Log-loss": "0,988 (tebakan berdasarkan frekuensi saja: 1,067)"}


@st.cache_resource
def muat_model(path):
    """Memuat pipeline sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


@st.cache_data
def muat_stats(path):
    """Memuat statistik terbaru tiap tim sekali saja."""
    return pd.read_csv(path)


# ---------- Memuat file dengan penanganan error ----------
try:
    model = muat_model(MODEL_PATH)
    stats = muat_stats(STATS_PATH)
except FileNotFoundError as e:
    st.error(f"File '{e.filename}' tidak ditemukan. "
             "Pastikan model_bola.pkl dan team_stats.csv berada satu folder dengan aplikasi.")
    st.stop()
except Exception as e:
    st.error(f"File gagal dimuat: {e}")
    st.stop()

# ---------- Tampilan ----------
st.title("⚽ Prediksi Hasil Pertandingan")
st.write("Pilih kompetisi dan dua tim untuk memperkirakan peluang menang kandang, seri, "
         "atau menang tandang.")

kompetisi = st.selectbox("Kompetisi", KOMPETISI)
if kompetisi == "Champions League":
    daftar = stats[stats["ikut_ucl"] == 1]["tim"].tolist()
else:
    daftar = stats[stats["liga"] == kompetisi]["tim"].tolist()
daftar = sorted(daftar)

col1, col2 = st.columns(2)
with col1:
    kandang = st.selectbox("Tim kandang", daftar, index=0)
with col2:
    tandang = st.selectbox("Tim tandang", daftar, index=min(1, len(daftar) - 1))

if st.button("Prediksi Pertandingan"):
    # Validasi input
    if kandang == tandang:
        st.error("Tim kandang dan tim tandang tidak boleh sama. Pilih dua tim yang berbeda.")
    else:
        k = stats[stats["tim"] == kandang].iloc[0]
        t = stats[stats["tim"] == tandang].iloc[0]
        if k["liga"] == "Liga lain" or t["liga"] == "Liga lain":
            st.warning("Salah satu tim berasal dari liga di luar tiga liga utama. Ratingnya hanya "
                       "dihitung dari laga Champions League sehingga prediksi kurang akurat.")
        # Inferensi
        try:
            data = pd.DataFrame([{
                "kompetisi": kompetisi,
                "elo_kandang": k["elo"], "elo_tandang": t["elo"],
                "selisih_elo": k["elo"] - t["elo"],
                "poin5_kandang": k["poin5"], "gol5_kandang": k["gol5"], "kebobolan5_kandang": k["kebobolan5"],
                "poin5_tandang": t["poin5"], "gol5_tandang": t["gol5"], "kebobolan5_tandang": t["kebobolan5"],
            }])
            proba = dict(zip(model.classes_, model.predict_proba(data)[0]))
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            st.subheader("Hasil Prediksi")
            c1, c2, c3 = st.columns(3)
            c1.metric(f"{kandang} menang", f"{proba['Menang Kandang'] * 100:.0f}%")
            c2.metric("Seri", f"{proba['Seri'] * 100:.0f}%")
            c3.metric(f"{tandang} menang", f"{proba['Menang Tandang'] * 100:.0f}%")

            unggul = max(proba, key=proba.get)
            kalimat = {"Menang Kandang": f"Peluang terbesar: {kandang} menang",
                       "Menang Tandang": f"Peluang terbesar: {tandang} menang",
                       "Seri": "Peluang terbesar: pertandingan berakhir seri"}[unggul]
            st.success(kalimat)

            st.bar_chart(pd.Series({f"{kandang} menang": proba["Menang Kandang"] * 100,
                                    "Seri": proba["Seri"] * 100,
                                    f"{tandang} menang": proba["Menang Tandang"] * 100}))
            st.caption("Statistik tim yang dipakai")
            st.dataframe(pd.DataFrame({
                "Tim": [kandang, tandang],
                "Rating Elo": [k["elo"], t["elo"]],
                "Poin 5 laga (rata-rata)": [k["poin5"], t["poin5"]],
                "Gol 5 laga": [k["gol5"], t["gol5"]],
                "Kebobolan 5 laga": [k["kebobolan5"], t["kebobolan5"]]}), hide_index=True)

# ---------- Informasi model ----------
with st.expander("Tentang model"):
    for kunci, nilai in INFO.items():
        st.write(f"**{kunci}:** {nilai}")
    st.caption("Sepak bola sulit diprediksi, jadi akurasi sekitar 52% sudah tergolong wajar. "
               "Model hampir tidak pernah menebak seri karena seri sulit dibedakan dari pola data.")

st.caption("Hasil merupakan estimasi berdasarkan data historis, bukan jaminan hasil pertandingan.")
