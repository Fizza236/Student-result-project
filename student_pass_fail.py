import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load Model
logistic_model = joblib.load("logistic_model.pkl")

# Page Configuration
st.set_page_config(
    page_title="Student Pass/Fail Prediction",
    page_icon="📚",
    layout="centered"
)

# Title
st.title("📚 Student Pass/Fail Prediction")

st.write("Predict whether a student is likely to Pass or Fail using Machine Learning.")

st.divider()

# Input Fields
attendance = st.number_input(
    "Attendance Percentage",
    min_value=0,
    max_value=100,
    step=1
)

homework = st.number_input(
    "Homework Percentage",
    min_value=0,
    max_value=100,
    step=1
)

midterm = st.number_input(
    "Midterm Score",
    min_value=0,
    max_value=100,
    step=1
)

study_hours = st.number_input(
    "Study Hours Per Week",
    min_value=0,
    max_value=50,
    step=1
)

st.divider()

# Prediction
if st.button("Predict"):

    test = pd.DataFrame({
        "attendance_pct": [attendance],
        "homework_pct": [homework],
        "midterm_score": [midterm],
        "study_hours_per_week": [study_hours]
    })

    prediction = logistic_model.predict(test)[0]

    if prediction == 1:
        st.success("🎉 Student is likely to PASS")
    else:
        st.error("❌ Student is likely to FAIL")