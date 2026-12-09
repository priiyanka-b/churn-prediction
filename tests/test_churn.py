import pytest

from train_model import train
from app import create_app


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("m") / "model.joblib"
    return train(model_path=str(path), verbose=False)


def test_model_beats_baseline(trained):
    _, metrics = trained
    assert metrics["roc_auc"] > 0.80
    assert metrics["pr_auc"] > metrics["churn_rate"] + 0.2


def _form(**over):
    base = {"tenure": "2", "MonthlyCharges": "95", "gender": "Male", "SeniorCitizen": "0",
            "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check"}
    base.update(over)
    return base


def test_risky_vs_safe_customer(trained):
    client = create_app(model=trained[0]).test_client()
    risky = client.post("/", data=_form()).get_data(as_text=True)
    safe = client.post("/", data=_form(tenure="70", MonthlyCharges="25", Contract="Two year",
                                       InternetService="No", PaymentMethod="Credit card (automatic)",
                                       OnlineSecurity="No internet service", OnlineBackup="No internet service",
                                       DeviceProtection="No internet service", TechSupport="No internet service",
                                       StreamingTV="No internet service", StreamingMovies="No internet service",
                                       Partner="Yes")).get_data(as_text=True)
    assert "High Risk" in risky
    assert "Low Risk" in safe


def test_bad_input_shows_error(trained):
    client = create_app(model=trained[0]).test_client()
    html = client.post("/", data=_form(tenure="-3")).get_data(as_text=True)
    assert "non-negative" in html
