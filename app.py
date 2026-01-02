from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load saved files
model = joblib.load("model/knn_model.pkl")
scaler = joblib.load("model/scaler.pkl")
gender_encoder = joblib.load("model/gender_encoder.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        gender = request.form["gender"]
        age = int(request.form["age"])
        smoking = int(request.form["smoking"])
        anxiety = int(request.form["anxiety"])
        peer_pressure = int(request.form["peer_pressure"])
        chronic_disease = int(request.form["chronic_disease"])
        fatigue = int(request.form["fatigue"])

        gender_encoded = gender_encoder.transform([gender])[0]

        features = np.array([[gender_encoded, age, smoking, anxiety,
                              peer_pressure, chronic_disease, fatigue]])

        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)

        result = "LUNG CANCER DETECTED" if prediction[0] == 1 else "NO LUNG CANCER"

        return render_template("index.html", prediction=result)

    except Exception as e:
        return render_template("index.html", prediction="Error: " + str(e))

if __name__ == "__main__":
    app.run(debug=True)
