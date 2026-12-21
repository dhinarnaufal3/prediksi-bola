# Prediksi Hasil Pertandingan Sepak Bola

Aplikasi Streamlit yang memperkirakan peluang menang kandang, seri, atau menang tandang
untuk Premier League, La Liga, Bundesliga, dan UEFA Champions League.

## Data
- Sumber: [openfootball](https://github.com/openfootball) (domain publik)
- 16.795 pertandingan, Agustus 2012 sampai Mei 2026 (musim 2025/26 ikut dipakai)

## Model
- Fitur: rating Elo kedua tim, performa 5 laga terakhir (poin, gol, kebobolan), dan kompetisi
- Semua fitur dihitung hanya dari laga sebelum pertandingan (tanpa kebocoran data)
- Algoritma: Logistic Regression dalam pipeline (StandardScaler dan OneHotEncoder), disimpan dengan joblib
- Data latih sampai musim 2023/24, data uji musim 2024/25 dan 2025/26 (pembagian berdasarkan waktu)
- Akurasi uji 51,8% (menebak selalu menang kandang: 44,4%), log-loss 0,988 (tebakan frekuensi: 1,067)
- Library: scikit-learn 1.9.1, pandas 3.0.5, joblib 1.6.0

## Menjalankan
    pip install -r requirements.txt
    streamlit run bola_app.py

## File
- `bola_app.py`: kode aplikasi
- `model_bola.pkl`: pipeline hasil serialisasi
- `team_stats.csv`: rating dan performa terbaru tiap tim
- `requirements.txt`: dependensi
