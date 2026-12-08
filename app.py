
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("customer_churn_model.pkl")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a customer is likely to leave "
    "a telecommunications service."
)

st.divider()

st.subheader("Enter Customer Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Customer Tenure (months)", 0, 72, 12)
    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0,
        max_value=200.0, value=70.0
    )
    total_charges = st.number_input(
        "Total Charges", min_value=0.0,
        value=840.0
    )
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    gender = st.selectbox("Gender", ["Female", "Male"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )
    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )

with col2:
    online_security = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

st.divider()

if st.button("Predict Customer Churn", type="primary"):

    customer = pd.DataFrame([{
        "SeniorCitizen": senior_citizen,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "gender": gender,
        "Partner": partner,
        "Dependents": dependents,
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
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method
    }])

    probability = model.predict_proba(customer)[0][1]

    threshold = 0.40

    st.subheader("Prediction Results")
    st.metric("Churn Probability", f"{probability * 100:.2f}%")
    st.progress(float(probability))

    if probability >= threshold:
        st.error("⚠️ Customer is likely to CHURN")
        st.write("Consider taking customer retention measures.")
    else:
        st.success("✅ Customer is likely to STAY")
        st.write("The model predicts a lower risk of churn.")
