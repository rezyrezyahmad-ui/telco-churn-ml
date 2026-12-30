import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Customer Churn", page_icon="📊", layout="centered")

import sklearn.compose._column_transformer as _ct

@st.cache_resource
def load_model():
    return joblib.load("model_churn.joblib")

model = load_model()

st.title("📊 Prediksi Risiko Customer Churn")
st.caption("Mini Project End-to-End Machine Learning (CRISP-DM) — Dataset Telco Customer Churn")

with st.form("churn_form"):
    st.subheader("Profil Pelanggan")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
        senior = st.selectbox("Lansia (Senior Citizen)", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
        partner = st.selectbox("Memiliki Pasangan", ["Yes", "No"])
        dependents = st.selectbox("Memiliki Tanggungan", ["Yes", "No"])
        tenure = st.slider("Masa Berlangganan (bulan)", 0, 72, 12)
        contract = st.selectbox("Jenis Kontrak", ["Month-to-month", "One year", "Two year"])

    with col2:
        phone_service = st.selectbox("Layanan Telepon", ["Yes", "No"])
        internet_service = st.selectbox("Layanan Internet", ["Fiber optic", "DSL", "No"])
        paperless = st.selectbox("Tagihan Tanpa Kertas (Paperless)", ["Yes", "No"])
        payment_method = st.selectbox(
            "Metode Pembayaran",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Biaya Bulanan ($)", min_value=15.0, max_value=150.0, value=70.0, step=1.0)
        total_charges = st.number_input(
            "Total Biaya Selama Ini ($)",
            min_value=0.0,
            max_value=10000.0,
            value=float(round(monthly_charges * max(tenure, 1), 2)),
            step=10.0,
        )

    st.subheader("Layanan Tambahan")
    c1, c2, c3 = st.columns(3)
    with c1:
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"], disabled=(phone_service == "No"))
        online_security = st.selectbox("Online Security", ["No", "Yes"], disabled=(internet_service == "No"))
    with c2:
        online_backup = st.selectbox("Online Backup", ["No", "Yes"], disabled=(internet_service == "No"))
        device_protection = st.selectbox("Device Protection", ["No", "Yes"], disabled=(internet_service == "No"))
    with c3:
        tech_support = st.selectbox("Tech Support", ["No", "Yes"], disabled=(internet_service == "No"))
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"], disabled=(internet_service == "No"))
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"], disabled=(internet_service == "No"))

    submitted = st.form_submit_button("Analisis Risiko Churn", type="primary")

if submitted:
    if phone_service == "No":
        multiple_lines = "No phone service"
    if internet_service == "No":
        online_security = online_backup = device_protection = "No internet service"
        tech_support = streaming_tv = streaming_movies = "No internet service"

    addon_values = [
        online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies,
    ]
    total_services = sum(1 for v in addon_values if v == "Yes")
    avg_charge = total_charges / (tenure + 1)

    input_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "TotalServices": total_services,
        "AvgChargePerMonth": avg_charge,
    }])

    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])

    st.divider()
    st.subheader("Hasil Prediksi")

    m1, m2 = st.columns(2)
    m1.metric("Status Prediksi", "Berisiko Churn" if pred == 1 else "Cenderung Bertahan")
    m2.metric("Probabilitas Churn", f"{prob * 100:.1f}%")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= 0.6:
        st.error("**Rekomendasi (Prioritas Tinggi):** Tawarkan promo migrasi ke kontrak 1–2 tahun, diskon retensi sementara, atau gratis layanan *Tech Support*.")
    elif prob >= 0.35:
        st.warning("**Rekomendasi (Waspada):** Kirim survei kepuasan pelanggan dan tawarkan bundling *add-on* ringan agar keterikatan meningkat.")
    else:
        st.success("**Rekomendasi (Aman):** Pertahankan kualitas layanan dan tawarkan program loyalitas reguler.")

    with st.expander("Lihat data input & fitur turunan"):
        st.dataframe(input_df)
