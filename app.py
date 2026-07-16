import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "titanic_model.pkl")

app = Flask(__name__)

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    if request.method == "GET":
        return jsonify({"message": "Use POST /predict with JSON input to get a survival prediction."})

    try:
        payload = request.get_json(silent=True) or {}
        if not payload:
            return jsonify({"error": "Please send JSON input."}), 400

        missing = [col for col in FEATURES if col not in payload]
        if missing:
            return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

        input_df = pd.DataFrame([payload], columns=FEATURES)
        prediction = int(model.predict(input_df)[0])

        return jsonify({
            "prediction": prediction,
            "result": "Survived" if prediction == 1 else "Did not survive",
            "input": payload,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    app.run(debug=True, host="0.0.0.0", port=port)
