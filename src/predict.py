
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/attrition_model.pkl")

def predict_employee(employee_data):
    df = pd.DataFrame([employee_data])

    probability = model.predict_proba(df)[0][1]
    risk_percentage = probability * 100

    if risk_percentage < 30:
        risk = "Low"
    elif risk_percentage <= 60:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "attrition_probability": round(risk_percentage, 2),
        "risk_category": risk
    }
