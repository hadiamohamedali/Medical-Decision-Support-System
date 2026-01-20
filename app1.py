# Import libraries
from fastapi import FastAPI
import joblib
import numpy as np

# Load model & encoders
model = joblib.load("model_side_effect.pkl")
le_dict = joblib.load("encoders.pkl")

# Initialize FastAPI
app = FastAPI(title="Drug Side Effect Prediction API")

# Risk level logic
def get_risk_level(chronic, pregnant):
    if pregnant == 1 or chronic == 1:
        return "High Risk"
    elif chronic == 1:
        return "Medium Risk"
    else:
        return "Low Risk"

# Recommendation logic
def get_recommendation(risk):
    if risk == "High Risk":
        return "Warning: Consult your doctor before using this medication."
    elif risk == "Medium Risk":
        return "Chronic patient: Monitor symptoms continuously"
    else:
        return "Low Risk"

# Prediction endpoint
@app.post("/predict")
def predict(data: dict):
    try:
        
        features = []
        for col in ['Drug class','Indications','Administration route','Contraindications','Warnings']:
            le = le_dict[col]
            value = data.get(col)
            if value not in le.classes_:
                return {"error": f"Value '{value}' not found in encoder for '{col}'"}
            features.append(le.transform([value])[0])

        
        features.append(data.get('Dosage mg', 0))
        features.append(data.get('Approval year', 2000))

        
        features_array = np.array([features])

        
        prediction = model.predict(features_array)[0]

        
        risk = get_risk_level(data.get('chronic',0), data.get('pregnant',0))
        recommendation = get_recommendation(risk)

        return {
            "has_side_effect": bool(prediction),
            "risk_level": risk,
            "recommendation": recommendation
        }
    except Exception as e:
        return {"error": str(e)}
