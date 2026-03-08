import numpy as np
import joblib
import os

MODEL_PATH = "models/fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"


def predict_transaction(features):

    if not os.path.exists(MODEL_PATH):
        return "Model not found"

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    features_array = np.array(features).reshape(1, -1)

    scaled = scaler.transform(features_array)

    prediction = model.predict(scaled)[0]

    probability = model.predict_proba(scaled)[0][1]

    if prediction == 1:

        return f"⚠️ Fraudulent Transaction | Risk Score: {probability:.2%}"

    else:

        return f"✅ Legitimate Transaction | Fraud Risk: {probability:.2%}"