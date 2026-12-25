# CryptoTrend AI — BTC/USD 4H Trend Prediction Dashboard

Dashboard **Streamlit** untuk memprediksi arah pergerakan harga Bitcoin (**BTC/USD**) pada horizon **4 jam (4H)** menggunakan data candlestick **1 jam (1H)** dari Bitstamp Public API dan model **XGBoost Classifier Standalone**.

## Struktur Proyek

```text
CryptoTrendAI_Streamlit/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── xgboost_model.json
│   ├── imputer.pkl
│   ├── label_encoder.pkl
│   ├── features.pkl
│   └── metadata.json
└── src/
    ├── __init__.py
    ├── bitstamp_api.py
    ├── data_processing.py
    ├── feature_engineering.py
    ├── prediction.py
    └── visualization.py
```

## Cara Menjalankan

1. Aktifkan virtual environment dan pastikan dependensi terpasang:
   ```powershell
   .venv\Scripts\pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```powershell
   .venv\Scripts\streamlit run app.py
   ```

## Catatan

- Prediksi (`LONG`, `SHORT`, `HOLD`) dihasilkan oleh model klasifikasi Machine Learning berdasarkan data historis dan indikator teknikal, bukan jaminan pergerakan harga maupun saran finansial.
- Aplikasi membutuhkan akses jaringan ke `https://www.bitstamp.net/api/v2/ohlc/btcusd/` untuk mengambil data pasar real-time.
