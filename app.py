import pickle

import pandas as pd
import streamlit as st


@st.cache_resource
def load_artifacts():
    with open("heart_disease_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("model_columns.pkl", "rb") as f:
        columns = pickle.load(f)
    return model, scaler, columns


model, scaler, model_columns = load_artifacts()

st.title("Heart Disease Prediction System")
st.caption("A learning project, not a medical diagnosis tool.")
st.write("Enter Patient Details")

# Ranges and category codes match the training data
age = st.number_input("Age", 18, 100, 55)
sex = st.selectbox("Sex", [0, 1], format_func=lambda v: "Male" if v == 1 else "Female")
chest_pain = st.selectbox("Chest Pain Type", [1, 2, 3, 4])
blood_pressure = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 130)
cholesterol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 245)
fasting_sugar = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl", [0, 1],
    format_func=lambda v: "Yes" if v == 1 else "No")
ekg = st.selectbox("Resting ECG Results", [0, 1, 2])
max_heart_rate = st.number_input("Maximum Heart Rate", 60, 220, 150)
angina = st.selectbox(
    "Exercise Induced Angina", [0, 1],
    format_func=lambda v: "Yes" if v == 1 else "No")
oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 7.0, 0.8, step=0.1)
slope = st.selectbox("Slope of Peak Exercise ST Segment", [1, 2, 3])
vessels = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
thal = st.selectbox("Thal", ["normal", "fixed_defect", "reversible_defect"])

if st.button("Predict"):
    input_data = pd.DataFrame([{
        "slope_of_peak_exercise_st_segment": slope,
        "resting_blood_pressure": blood_pressure,
        "chest_pain_type": chest_pain,
        "num_major_vessels": vessels,
        "fasting_blood_sugar_gt_120_mg_per_dl": fasting_sugar,
        "resting_ekg_results": ekg,
        "serum_cholesterol_mg_per_dl": cholesterol,
        "oldpeak_eq_st_depression": oldpeak,
        "sex": sex,
        "age": age,
        "max_heart_rate_achieved": max_heart_rate,
        "exercise_induced_angina": angina,
        # Same one-hot encoding as training (fixed_defect is the baseline)
        "thal_normal": int(thal == "normal"),
        "thal_reversible_defect": int(thal == "reversible_defect"),
    }])

    # A missing column raises an error instead of being silently set to 0
    input_scaled = scaler.transform(input_data[model_columns])

    if model.predict(input_scaled)[0] == 1:
        st.error("Model predicts: heart disease likely")
    else:
        st.success("Model predicts: heart disease unlikely")
