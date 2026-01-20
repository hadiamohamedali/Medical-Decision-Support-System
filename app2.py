from fastapi import FastAPI
import joblib
import numpy as np

# Load saved objects
model = joblib.load("heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
features = joblib.load("heart_features.pkl")

# Initialize FastAPI
app = FastAPI(title="Heart Disease Prediction API")

@app.post("/predict")
def predict_heart(data: dict):
    try:
        # Arrange input features
        input_data = [data[feature] for feature in features]
        input_array = np.array(input_data).reshape(1, -1)

        # Scale
        input_scaled = scaler.transform(input_array)

        # Prediction
        prediction = int(model.predict(input_scaled)[0])
        probability = float(model.predict_proba(input_scaled)[0][1])

        return {
            "heart_disease": prediction,
            "risk_probability": round(probability, 3)
        }

    except Exception as e:
        return {"error": str(e)}
