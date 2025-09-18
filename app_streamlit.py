import streamlit as st
import pandas as pd
import joblib 

# Load model
model = joblib.load("model_klasifikasi_kualitas_kopi.joblib")

st.title("☕️ Kualitas Kopi")
st.markdown("Aplikasi machine learning untuk memprediksi kualitas kopi: **Baik, Sedang, Buruk**")

# Input user sesuai dataset
kafein = st.slider("Kadar Kafein", 50, 200, 90, 1)
keasaman = st.slider("Tingkat Keasaman", 2.0, 10.0, 5.0, 0.1)
jenis = st.selectbox("Jenis Proses", ["Natural", "Washed", "Honey"])

if st.button("Prediksi"):
    # Buat DataFrame sesuai format data latih
    data_baru = pd.DataFrame([[kafein, keasaman, jenis]],
                             columns=["Kadar Kafein", "Tingkat Keasaman", "Jenis Proses"])
    
    # Prediksi
    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    
    st.success(f"Model memprediksi *{prediksi}* dengan keyakinan {presentase*100:.2f}%")
    st.balloons()

st.divider()
st.caption("Dibuat oleh ☕️**Adelia Safitri**")