import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page settings
# -----------------------------
st.set_page_config(
    page_title="Incubator Predictive Maintenance",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# Custom CSS styling
# -----------------------------
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fb;
    }

    .title-box {
        background: linear-gradient(90deg, #0f4c81, #1f77b4);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    .section-box {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.08);
        margin-bottom: 20px;
    }

    .result-normal {
        background-color: #d4edda;
        color: #155724;
        padding: 15px;
        border-radius: 10px;
        font-weight: bold;
        font-size: 18px;
    }

    .result-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 15px;
        border-radius: 10px;
        font-weight: bold;
        font-size: 18px;
    }

    .result-failure {
        background-color: #f8d7da;
        color: #721c24;
        padding: 15px;
        border-radius: 10px;
        font-weight: bold;
        font-size: 18px;
    }

    .recommend-box {
        background-color: #eef4ff;
        color: #0f2f5f;
        padding: 15px;
        border-radius: 10px;
        font-size: 16px;
        margin-top: 10px;
    }

    .parts-box {
        background-color: #f9fafc;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin-top: 10px;
    }

    div.stButton > button {
        background-color: #0f4c81;
        color: white;
        border-radius: 10px;
        height: 50px;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
        border: none;
    }

    div.stButton > button:hover {
        background-color: #1f77b4;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("model/incubator_model.pkl")
# If path error happens, use:
# model = joblib.load("../model/incubator_model.pkl")

# -----------------------------
# Functions
# -----------------------------
def suggest_parts_to_check(
    temperature,
    humidity,
    alarm_count,
    device_age,
    last_maintenance_days,
    sensor_error,
    repair_history
):
    parts = []

    if temperature < 32 or temperature > 37:
        parts.append("Temperature sensor or heating control system")

    if humidity < 40 or humidity > 70:
        parts.append("Humidity sensor or humidification system")

    if alarm_count >= 4:
        parts.append("Alarm system and related monitoring components")

    if sensor_error == 1:
        parts.append("Sensor module and calibration system")

    if last_maintenance_days >= 90:
        parts.append("Preventive maintenance overdue: inspect filters, calibration, and internal components")

    if device_age >= 6 or repair_history >= 3:
        parts.append("Aging components or general wear and tear")

    if not parts:
        parts.append("No specific component currently requires urgent inspection")

    return parts


def get_prediction_result(prediction_value):
    if prediction_value == 0:
        return "Normal", "Continue routine monitoring."
    elif prediction_value == 1:
        return "Warning", "Schedule maintenance soon."
    else:
        return "Potential Failure", "Immediate maintenance is required."


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("About This Project")
st.sidebar.write(
    "This application predicts the maintenance condition of neonatal incubators "
    "using machine learning based on operational and maintenance parameters."
)
st.sidebar.info("Developed for Graduation Project")
st.sidebar.write("Classes:")
st.sidebar.write("- Normal")
st.sidebar.write("- Warning")
st.sidebar.write("- Potential Failure")

# -----------------------------
# Title
# -----------------------------
st.markdown("""
    <div class="title-box">
        <h1>Predictive Maintenance of Neonatal Incubators</h1>
        <p>Machine Learning-Based Decision Support System</p>
    </div>
""", unsafe_allow_html=True)

# -----------------------------
# Layout
# -----------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Enter Incubator Data")

    temperature = st.number_input("Temperature (°C)", min_value=0.0, value=36.5, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, value=55.0, step=1.0)
    alarm_count = st.number_input("Alarm Count", min_value=0, value=1, step=1)
    device_age = st.number_input("Device Age (years)", min_value=0, value=2, step=1)
    last_maintenance_days = st.number_input("Days Since Last Maintenance", min_value=0, value=30, step=1)
    sensor_error = st.selectbox("Sensor Error", [0, 1])
    repair_history = st.number_input("Repair History Count", min_value=0, value=0, step=1)

    predict_button = st.button("Predict Condition")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("Prediction Results")

    if predict_button:
        new_data = pd.DataFrame([{
            "temperature": temperature,
            "humidity": humidity,
            "alarm_count": alarm_count,
            "device_age": device_age,
            "last_maintenance_days": last_maintenance_days,
            "sensor_error": sensor_error,
            "repair_history": repair_history
        }])

        prediction = model.predict(new_data)[0]
        result, recommendation = get_prediction_result(prediction)
        parts_to_check = suggest_parts_to_check(
            temperature,
            humidity,
            alarm_count,
            device_age,
            last_maintenance_days,
            sensor_error,
            repair_history
        )

        if result == "Normal":
            st.markdown(f'<div class="result-normal">Prediction: {result}</div>', unsafe_allow_html=True)
        elif result == "Warning":
            st.markdown(f'<div class="result-warning">Prediction: {result}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-failure">Prediction: {result}</div>', unsafe_allow_html=True)

        st.markdown(
            f'<div class="recommend-box"><b>Maintenance Recommendation:</b> {recommendation}</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="parts-box"><b>Likely Parts to Inspect:</b><ul>', unsafe_allow_html=True)
        for part in parts_to_check:
            st.markdown(f"<li>{part}</li>", unsafe_allow_html=True)
        st.markdown("</ul></div>", unsafe_allow_html=True)

    else:
        st.info("Enter incubator data and click 'Predict Condition' to view results.")

    st.markdown('</div>', unsafe_allow_html=True)