import streamlit as st
import pandas as pd
import pickle

# ---------------- LOAD FILES ---------------- #
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="Churn Prediction", layout="wide")

# ---------------- CUSTOM CSS ---------------- #
st.markdown(
    """
    <style>
    .main {background-color: #0e1117;}
    h1, h2, h3 {color: #00ffd5;}
    .stButton>button {
        background-color: #00ffd5;
        color: black;
        font-weight: bold;
        border-radius: 10px;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# ---------------- HEADER ---------------- #
st.markdown("<h1>AI Customer Churn Prediction System</h1>", unsafe_allow_html=True)
st.markdown("### Predict customer churn using Machine Learning")

# ---------------- HERO IMAGE ---------------- #
st.image(
    "https://images.unsplash.com/photo-1551288049-bebda4e38f71",
    use_container_width=True,
)

st.markdown("---")

# ---------------- INPUT LAYOUT ---------------- #
col1, col2 = st.columns(2)

with col1:
    st.image(
        "https://images.unsplash.com/photo-1522202176988-66273c2fd55f",
        use_container_width=True,
    )
    st.subheader("Customer Details")

    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly = st.slider("Monthly Charges", 10, 150, 50)
    total = st.slider("Total Charges", 0, 10000, 1000)

with col2:
    st.image(
        "https://cdn.pixabay.com/photo/2017/10/10/21/48/analysis-2832813_1280.jpg",
        use_container_width=True,
    )
    st.subheader("Service Details")

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

# ---------------- PREPARE INPUT ---------------- #
input_dict = {col: 0 for col in columns}

# Numerical
input_dict["tenure"] = tenure
input_dict["MonthlyCharges"] = monthly
input_dict["TotalCharges"] = total

# Contract
if contract == "One year":
    input_dict["Contract_One year"] = 1
elif contract == "Two year":
    input_dict["Contract_Two year"] = 1

# Internet
if internet == "Fiber optic":
    input_dict["InternetService_Fiber optic"] = 1
elif internet == "No":
    input_dict["InternetService_No"] = 1

# Payment
if payment == "Electronic check":
    input_dict["PaymentMethod_Electronic check"] = 1
elif payment == "Mailed check":
    input_dict["PaymentMethod_Mailed check"] = 1
elif payment == "Credit card (automatic)":
    input_dict["PaymentMethod_Credit card (automatic)"] = 1

# Create DataFrame
input_df = pd.DataFrame([input_dict])

# CRITICAL: maintain column order
input_df = input_df[columns]

# ---------------- BUTTON ---------------- #
if st.button("🔍 Predict Churn"):

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")

    # ---------------- RESULT ---------------- #
    if prediction[0] == 1:
        st.error("⚠️ HIGH RISK: Customer likely to churn")
    else:
        st.success("✅ LOW RISK: Customer will stay")

    # ---------------- PROGRESS BAR ---------------- #
    st.progress(int(probability * 100))

    st.write(f"### 🔢 Churn Probability: {probability:.2f}")

    # ---------------- INSIGHTS ---------------- #
    st.markdown("### 💡 Business Insights")

    if probability > 0.7:
        st.warning("👉 High risk customer! Offer discounts or retention plan.")
    elif probability > 0.4:
        st.info("👉 Medium risk. Monitor engagement and improve experience.")
    else:
        st.success("👉 Customer is stable. No immediate action needed.")

# ---------------- FOOTER ---------------- #
st.markdown("---")

st.markdown(
    """
<div style="text-align:center; padding:10px;">
    <p>Built by <b>Surya Yadav</b> © 2026 | AI ML Project</p>
    <p>🌐 <a href="https://suryaportfolio-murex.vercel.app/" target="_blank">
    Visit My Portfolio</a></p>
</div>
""",
    unsafe_allow_html=True,
)
