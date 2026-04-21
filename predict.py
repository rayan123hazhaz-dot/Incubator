import joblib
import pandas as pd

# Load the trained model
model = joblib.load("model/incubator_model.pkl")

# New incubator data with correct feature names
new_data = pd.DataFrame([{
    "temperature": 39,
    "humidity": 75,
    "alarm_count": 5,
    "device_age": 7,
    "last_maintenance_days": 120,
    "sensor_error": 1,
    "repair_history": 3
}])

# Make prediction
prediction = model.predict(new_data)

# Convert number to text
if prediction[0] == 0:
    result = "Normal"
elif prediction[0] == 1:
    result = "Warning"
else:
    result = "Potential Failure"

print("Prediction:", result)