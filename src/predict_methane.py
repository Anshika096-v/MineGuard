
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models/methane_alarm_model.joblib")

# Load the saved model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]


def predict_methane(sensor_readings):

    # Arrange sensor values in the correct order
    input_data = pd.DataFrame(
        [[sensor_readings[name] for name in features]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]
    alarm_probability = probabilities[
        list(model.classes_).index(1)
    ]

    if prediction == 1:
        result = "ALARM PREDICTED"
    else:
        result = "NORMAL"

    return {
        "prediction": int(prediction),
        "result": result,
        "alarm_probability": round(
            float(alarm_probability) * 100, 2
        )
    }


# Test with sample sensor readings
if __name__ == "__main__":

    sample_readings = {
        "MM252": 0.3,
        "MM261": 0.4,
        "MM262": 0.2,
        "MM263": 0.5,
        "MM264": 0.4,
        "MM256": 0.6,
        "MM211": 0.5
    }

    output = predict_methane(sample_readings)

    print("\n--- MINEGUARD METHANE PREDICTION ---")
    print("Result:", output["result"])
    print("Alarm probability:", output["alarm_probability"], "%")
