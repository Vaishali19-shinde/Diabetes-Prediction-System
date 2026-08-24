import streamlit as st
import numpy as np
import pickle

# Set page configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Load your pre-trained Machine Learning model (e.g., trained with scikit-learn)
# Make sure 'diabetes_model.pkl' is in the same directory as this file
@st.cache_resource
def load_model():
    try:
        with open('diabetes_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        return None

model = load_model()

st.title("🩺 Patient Diabetes Prediction")
st.write("Enter the medical details of the patient below to check their diabetes status.")

st.markdown("---")

# User Input Form
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose Level (mg/dL)", min_value=0, max_value=300, value=120)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=180, value=70)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin Level (mu U/ml)", min_value=0, max_value=900, value=80)
    bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=30)

st.markdown("---")

# Prediction Trigger
if st.button("Predict Diabetes Status", type="primary"):
    # Combine inputs into a numpy array for inference
    input_features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    
    if model is not None:
        prediction = model.predict(input_features)[0]
        
        if prediction == 1:
            st.error("⚠️ **Result:** Patient is likely **DIABETIC** (Positive).")
        else:
            st.success("✅ **Result:** Patient is likely **NOT DIABETIC** (Negative).")
    else:
        # Fallback dummy logic if 'diabetes_model.pkl' is not provided
        st.warning("Model file `diabetes_model.pkl` not found. Showing mock result:")
        if glucose > 140 or bmi > 30:
            st.error("⚠️ **Result:** Patient is likely **DIABETIC** (Positive).")
        else:
            st.success("✅ **Result:** Patient is likely **NOT DIABETIC** (Negative).")

st.info("💡 **Note:** This model is designed for screening assistance and does not replace medical professional judgment.")