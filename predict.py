
import joblib
import pandas as pd

# Load the trained pipeline
model = joblib.load("customer_churn_model.pkl")

# Sample customer details
customer = pd.DataFrame([{
    "SeniorCitizen": 0,
    "tenure": 5,
    "MonthlyCharges": 85.50,
    "TotalCharges": 427.50,
    "gender": "Female",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
}])

# Predict churn probability
probability = model.predict_proba(customer)[0][1]

# Selected threshold from validation
threshold = 0.40

print(f"Churn Probability: {probability * 100:.2f}%")

if probability >= threshold:
    print("Prediction: Customer is likely to CHURN")
else:
    print("Prediction: Customer is likely to STAY")
