import streamlit as st
import joblib
import numpy as np

# ---------------------------
# Load saved objects
# ---------------------------
heart_model = joblib.load("heart_model.pkl")
heart_scaler = joblib.load("heart_scaler.pkl")
heart_features = joblib.load("heart_features.pkl")

drug_model = joblib.load("model_side_effect.pkl")
drug_encoders = joblib.load("encoders.pkl")

# ---------------------------
# App Title
# ---------------------------
st.title("Medical Decision Support System")

# ---------------------------
# Patient Info
# ---------------------------
st.header("Patient Information")
patient_data = {}
for feature in heart_features:
    if feature == "Sex":
        sex = st.selectbox("Sex", options=["Male", "Female"])
        patient_data['Sex'] = 1 if sex=="Male" else 0
    elif feature == "Exang":
        exang = st.selectbox("Exercise Induced Angina (Exang)", options=["Yes", "No"])
        patient_data['Exang'] = 1 if exang=="Yes" else 0
    else:
        patient_data[feature] = st.number_input(feature, value=0.0)

# Chronic and Pregnant
st.subheader("Patient Condition")
chronic = st.checkbox("Chronic Patient")
pregnant = st.checkbox("Pregnant")
patient_data['chronic'] = 1 if chronic else 0
patient_data['pregnant'] = 1 if pregnant else 0

# ---------------------------
# Drug Info
# ---------------------------
st.header("Drug Information")
drug_data = {}
# Add Approval year and Dosage mg as numeric inputs
for col in ['Drug class','Indications','Dosage mg','Administration route','Contraindications','Warnings','Approval year']:
    if col in ['Dosage mg', 'Approval year']:
        drug_data[col] = st.number_input(col, value=0.0)
    else:
        le = drug_encoders[col]
        drug_data[col] = st.selectbox(col, options=le.classes_)

# ---------------------------
# Prediction Button
# ---------------------------
if st.button("Predict"):

    # --- Heart Prediction ---
    try:
        X_input = np.array([patient_data[feat] for feat in heart_features]).reshape(1, -1)
        X_input_scaled = heart_scaler.transform(X_input)

        heart_pred = int(heart_model.predict(X_input_scaled)[0])
        heart_prob = float(heart_model.predict_proba(X_input_scaled)[0][1])

        if heart_prob < 0.4:
            heart_risk = "Low"
        elif heart_prob < 0.7:
            heart_risk = "Medium"
        else:
            heart_risk = "High"

        st.subheader("Heart Disease Prediction")
        st.write(f"Prediction: {'Diseased' if heart_pred==1 else 'Healthy'}")
        st.write(f"Probability: {heart_prob:.3f}")
        st.write(f"Risk Level: {heart_risk}")
    except Exception as e:
        st.error(f"Error in Heart Prediction: {e}")

    # --- Drug Side Effect Prediction ---
    try:
        drug_features = []
        for col in ['Drug class','Indications','Administration route','Contraindications','Warnings','Approval year']:
            if col in drug_encoders:
                le = drug_encoders[col]
                value = drug_data[col]
                drug_features.append(le.transform([value])[0])
            else:
                drug_features.append(float(drug_data[col]))

        # Dosage mg
        drug_features.append(float(drug_data['Dosage mg']))

        drug_input = np.array([drug_features])
        drug_pred = int(drug_model.predict(drug_input)[0])

        # Risk for Drug
        if pregnant or chronic:
            drug_risk = "High Risk"
            recommendation = "Warning: Consult your doctor before using this medication."
        elif chronic:
            drug_risk = "Medium Risk"
            recommendation = "Chronic patient: Monitor symptoms continuously"
        else:
            drug_risk = "Low Risk"
            recommendation = "Low Risks"

        st.subheader("Drug Side Effect Prediction")
        st.write(f"Has Side Effect: {'Yes' if drug_pred==1 else 'No'}")
        st.write(f"Risk Level: {drug_risk}")
        st.write(f"Recommendation: {recommendation}")
    except Exception as e:
        st.error(f"Error in Drug Prediction: {e}")
