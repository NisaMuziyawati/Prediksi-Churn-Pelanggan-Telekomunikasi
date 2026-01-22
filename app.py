import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from xgboost import XGBClassifier

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prediksi Churn Pelanggan Telekomunikasi",
    layout="wide"
)

# Zoom global agar dashboard lebih nyaman dibaca
st.markdown(
    """
    <style>
    html {
        zoom: 1.15;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Prediksi Churn Pelanggan Telekomunikasi")
st.write(
    "Aplikasi ini membandingkan **Logistic Regression** (baseline) dan "
    "**XGBoost** (advanced) untuk memprediksi kemungkinan pelanggan "
    "berhenti berlangganan (*churn*)."
)

# =====================================================
# LOAD & PREPROCESS DATA
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv("Telco-Customer-Churn.csv")

    # Cleaning
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    df.drop("customerID", axis=1, inplace=True)

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # One-hot encoding
    df_encoded = pd.get_dummies(df, drop_first=True)
    return df_encoded

df = load_data()

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# MODELING
# =====================================================
# Logistic Regression (Baseline)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_scaled, y_train)

y_pred_lr = logreg.predict(X_test_scaled)
f1_lr = f1_score(y_test, y_pred_lr)

# XGBoost (Advanced)
xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)
xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)
f1_xgb = f1_score(y_test, y_pred_xgb)

# Tentukan model terbaik
if f1_xgb > f1_lr:
    best_model_name = "XGBoost"
    best_model = xgb
else:
    best_model_name = "Logistic Regression"
    best_model = logreg

# =====================================================
# KPI RINGKASAN
# =====================================================
st.subheader("Ringkasan Dataset & Model")

col1, col2, col3, col4 = st.columns(4)

total_customer = len(df)
churn_rate = df["Churn"].mean() * 100
best_f1 = max(f1_lr, f1_xgb)

col1.metric("Total Pelanggan", total_customer)
col2.metric("Churn Rate", f"{churn_rate:.2f}%")
col3.metric("F1-Score Terbaik", f"{best_f1:.3f}")
col4.metric("Model Terpilih", best_model_name)

# =====================================================
# EVALUASI MODEL
# =====================================================
st.subheader("Perbandingan Performa Model (F1-Score)")

result_df = pd.DataFrame({
    "Model": ["Logistic Regression", "XGBoost"],
    "F1-Score": [f1_lr, f1_xgb]
})

st.table(result_df)

st.subheader("Grafik Perbandingan F1-Score")
st.bar_chart(result_df.set_index("Model"))

st.info(
    f"📌 Berdasarkan evaluasi menggunakan **F1-Score**, "
    f"model **{best_model_name}** dipilih sebagai model terbaik "
    "dan digunakan pada tahap deployment."
)

# =====================================================
# DISTRIBUSI CHURN
# =====================================================
st.subheader("Distribusi Churn Pelanggan")

churn_dist = df["Churn"].value_counts().rename({
    0: "Tidak Churn",
    1: "Churn"
})
st.bar_chart(churn_dist)

st.caption(
    "Distribusi ini menunjukkan adanya ketidakseimbangan kelas, "
    "sehingga metrik F1-Score lebih relevan dibandingkan akurasi."
)

# =====================================================
# FEATURE IMPORTANCE (XGBOOST)
# =====================================================
st.subheader("Fitur Paling Berpengaruh terhadap Churn")

importance_df = pd.DataFrame({
    "Fitur": X.columns,
    "Importance": xgb.feature_importances_
}).sort_values(by="Importance", ascending=False).head(10)

st.bar_chart(importance_df.set_index("Fitur"))

# =====================================================
# SIDEBAR - INPUT USER
# =====================================================
st.sidebar.header("Simulasi Prediksi Churn")

tenure = st.sidebar.slider("Lama Berlangganan (bulan)", 0, 72, 12)
monthly = st.sidebar.number_input(
    "Biaya Bulanan",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)
total = st.sidebar.number_input(
    "Total Biaya",
    min_value=0.0,
    max_value=10000.0,
    value=500.0
)

threshold = st.sidebar.slider(
    "Threshold Keputusan Churn",
    0.3, 0.7, 0.5, 0.05
)

# =====================================================
# PREDIKSI
# =====================================================
st.subheader("Hasil Prediksi")

if st.sidebar.button("Prediksi Churn"):
    # Baseline input (nilai rata-rata)
    input_data = X.mean().to_frame().T
    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = monthly
    input_data["TotalCharges"] = total

    if best_model_name == "XGBoost":
        prob = best_model.predict_proba(input_data)[0][1]
    else:
        input_scaled = scaler.transform(input_data)
        prob = best_model.predict_proba(input_scaled)[0][1]

    st.progress(int(prob * 100))
    st.write(f"Probabilitas Churn: **{prob:.2f}**")

    st.caption(
        f"Keputusan churn ditentukan menggunakan threshold **{threshold}**."
    )

    if prob >= threshold:
        st.error("⚠️ Pelanggan Berpotensi Churn")
        st.warning(
            "Pelanggan memiliki risiko tinggi untuk berhenti berlangganan. "
            "Disarankan dilakukan strategi retensi seperti promo atau peningkatan layanan."
        )
    else:
        st.success("✅ Pelanggan Tidak Churn")
        st.success(
            "Pelanggan memiliki risiko churn yang rendah."
        )
