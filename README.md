# Medical Decision Support System (Heart Disease & Drug Side Effect Prediction)

This project is a **Medical Decision Support System** designed to help doctors and patients assess **heart disease risk** and **drug side effect risk** based on patient data and drug information.

---

## 📂 Project Components
- **Heart Disease Prediction**: A Machine Learning model to predict the likelihood of heart disease using patient features such as age, sex, blood pressure, cholesterol, etc.  
- **Drug Side Effect Prediction**: A Random Forest model to predict if a drug may cause side effects, along with risk assessment.  
- **FastAPI**: REST API to receive input data and return predictions.  
- **Streamlit**: Interactive user interface for real-time predictions.

---

## 🛠️ Tools & Libraries
- Python 3.10
- Pandas, NumPy, Seaborn, Matplotlib
- scikit-learn (Logistic Regression, Random Forest)
- joblib
- Streamlit
- FastAPI, Uvicorn

---

## 🚀 How to Run

### 1. To run the Streamlit interface:
```bash
streamlit run app.py
