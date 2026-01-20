from fastapi import FastAPI
import joblib
import numpy as np

# Load Heart model
heart_model = joblib.load("heart_model.pkl")
heart_scaler = joblib.load("heart_scaler.pkl")
heart_features = joblib.load("heart_features.pkl")

# Load Drug model
drug_model = joblib.load("model_side_effect.pkl")
drug_encoders = joblib.load("encoders.pkl")  # dict of LabelEncoders

app = FastAPI(title="Heart + Drug Side Effect API")

@app.post("/predict")
def predict_combined(data: dict):
    try:
        # --------- Heart Disease Prediction ---------
        heart_input = data.get("heart", {})
        X_h = np.array([heart_input.get(f, 0) for f in heart_features]).reshape(1, -1)
        X_h_scaled = heart_scaler.transform(X_h)

        heart_pred = int(heart_model.predict(X_h_scaled)[0])
        heart_prob = float(heart_model.predict_proba(X_h_scaled)[0][1])

        # --------- Drug Side Effect Prediction ---------
        drug_input = data.get("drug", {})
        X_d = []
        for col in ['Drug class','Indications','Administration route','Contraindications','Warnings']:
            le = drug_encoders[col]
            X_d.append(le.transform([drug_input.get(col, "")])[0] if drug_input.get(col,"") in le.classes_ else -1)
        X_d.append(drug_input.get('Dosage mg',0))
        X_d.append(drug_input.get('Approval year',0))

        drug_pred = bool(drug_model.predict([X_d])[0])
        risk_level = "High Risk" if drug_input.get('chronic',0)==1 or drug_input.get('pregnant',0)==1 else "Low Risk"
        recommendation = "Consult doctor!" if risk_level=="High Risk" else "Low risk"

        return {
            "heart_disease": {
                "prediction": heart_pred,
                "risk_probability": round(heart_prob,3)
            },
            "drug_side_effect": {
                "has_side_effect": drug_pred,
                "risk_level": risk_level,
                "recommendation": recommendation
            }
        }

    except Exception as e:
        return {"error": str(e)}
