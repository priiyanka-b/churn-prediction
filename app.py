import os

import joblib
import pandas as pd
from flask import Flask, render_template, request

from train_model import MODEL_PATH, train

# Each form field: label and its options (a list, or a value-to-text mapping). Order is page order.
FIELDS = {
    "gender": ("Gender", ["Female", "Male"]),
    "SeniorCitizen": ("Senior citizen", {"0": "No", "1": "Yes"}),
    "Partner": ("Has partner", ["No", "Yes"]),
    "Dependents": ("Has dependents", ["No", "Yes"]),
    "PhoneService": ("Phone service", ["No", "Yes"]),
    "MultipleLines": ("Multiple lines", ["No", "No phone service", "Yes"]),
    "InternetService": ("Internet service", ["DSL", "Fiber optic", "No"]),
    "OnlineSecurity": ("Online security", ["No", "No internet service", "Yes"]),
    "OnlineBackup": ("Online backup", ["No", "No internet service", "Yes"]),
    "DeviceProtection": ("Device protection", ["No", "No internet service", "Yes"]),
    "TechSupport": ("Tech support", ["No", "No internet service", "Yes"]),
    "StreamingTV": ("Streaming TV", ["No", "No internet service", "Yes"]),
    "StreamingMovies": ("Streaming movies", ["No", "No internet service", "Yes"]),
    "Contract": ("Contract", ["Month-to-month", "One year", "Two year"]),
    "PaperlessBilling": ("Paperless billing", ["No", "Yes"]),
    "PaymentMethod": (
        "Payment method",
        ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"],
    ),
}
HIGH_RISK_THRESHOLD = 0.6


def load_model():
    # The model file is generated, not committed: train it on first run.
    if not os.path.exists(MODEL_PATH):
        train(verbose=False)
    return joblib.load(MODEL_PATH)


def create_app(model=None):
    app = Flask(__name__)
    app.config["MODEL"] = model if model is not None else load_model()

    @app.route("/", methods=["GET", "POST"])
    def home():
        probability = risk = error = None
        form = request.form if request.method == "POST" else {}

        if request.method == "POST":
            try:
                tenure = float(form["tenure"])
                monthly = float(form["MonthlyCharges"])
                if tenure < 0 or monthly < 0:
                    raise ValueError
                row = {name: form.get(name, options[0] if isinstance(options, list) else "0")
                       for name, (_, options) in FIELDS.items()}
                row["SeniorCitizen"] = int(row["SeniorCitizen"])
                row["tenure"] = tenure
                row["MonthlyCharges"] = monthly
                # Estimated, assuming the monthly charge was constant for the whole tenure.
                row["TotalCharges"] = tenure * monthly
                probability = float(app.config["MODEL"].predict_proba(pd.DataFrame([row]))[0, 1])
                risk = "High" if probability >= HIGH_RISK_THRESHOLD else "Low"
            except (KeyError, ValueError):
                error = "Enter a non-negative tenure and monthly charge."

        return render_template("index.html", fields=FIELDS, form=form,
                               probability=probability, risk=risk, error=error)

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
