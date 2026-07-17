import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Stress Level Predictor", layout="centered")

st.title("🧠 Stress Level Predictor")

# ==========================
# Load Model & Files
# ==========================
model = joblib.load("linear_regression_model.pkl")
diet_encoder = joblib.load("diet_encoder.pkl")
weather_encoder = joblib.load("weather_encoder.pkl")
scaler = joblib.load("scaler.pkl")

# ==========================
# User Input
# ==========================

sleep_hours = st.number_input("Sleep Hours", 0.0, 24.0, 7.0)
screen_time = st.number_input("Screen Time", 0.0, 24.0, 5.0)
exercise_minutes = st.number_input("Exercise Minutes", 0, 300, 30)
daily_pending_tasks = st.number_input("Daily Pending Tasks", 0, 50, 5)
interruptions = st.number_input("Interruptions", 0, 100, 5)
fatigue_level = st.slider("Fatigue Level", 1, 10, 5)
social_hours = st.number_input("Social Hours", 0.0, 24.0, 2.0)
coffee_cups = st.number_input("Coffee Cups", 0, 20, 2)
mood_score = st.slider("Mood Score", 1, 10, 5)

diet_options = {
    "Poor": 0,
    "Average": 1,
    "BodyBuilding Diet": 2
}

diet_quality = st.selectbox(
    "Diet Quality",
    list(diet_options.keys())
)

diet_encoded = diet_options[diet_quality]


weather_options = {
    "Sunny": 0,
    "Cloudy": 1,
    "Rainy": 2
}

weather = st.selectbox(
    "Weather",
    list(weather_options.keys())
)

weather_encoded = weather_options[weather]

# ==========================
# Prediction
# ==========================

if st.button("Predict"):
    
    input_df = pd.DataFrame({
        "sleep_hours":[sleep_hours],
        "screen_time":[screen_time],
        "exercise_minutes":[exercise_minutes],
        "daily_pending_tasks":[daily_pending_tasks],
        "interruptions":[interruptions],
        "fatigue_level":[fatigue_level],
        "social_hours":[social_hours],
        "coffee_cups":[coffee_cups],
        "diet_quality":[diet_encoded],
        "weather":[weather_encoded],
        "mood_score":[mood_score]
    })

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)
    stress = prediction[0]

    if stress < 3:
        st.success(f"🟢 Predicted Stress Level : LOW ({stress:.2f})")

    elif stress < 5:
        st.warning(f"🟡 Predicted Stress Level : MEDIUM ({stress:.2f})")

    else:
        st.error(f"🔴 Predicted Stress Level : HIGH ({stress:.2f})")