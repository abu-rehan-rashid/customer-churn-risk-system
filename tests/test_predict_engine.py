import os

import pandas as pd
import pytest

from src.predict import HIGH_RISK_CUTOFF, MEDIUM_RISK_CUTOFF, ChurnRiskEngine
from src.train import train

BASE_ROW = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 6,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 510.0,
}


@pytest.fixture(scope="module")
def engine():
    if not os.path.exists("models/churn_pipeline.pkl"):
        train(data_path="data/churn_data.csv", models_dir="models")
    return ChurnRiskEngine("models/churn_pipeline.pkl")


def make_frame(**overrides):
    row = {**BASE_ROW, **overrides}
    return pd.DataFrame([row], dtype=object)


def test_blank_total_charges_is_filled_for_brand_new_customer(engine):
    result = engine.predict_risk(make_frame(tenure=0, TotalCharges=" "))
    prob = float(result.iloc[0]["churn_probability"])
    assert 0.0 <= prob <= 1.0


def test_blank_total_charges_is_rejected_for_existing_customer(engine):
    with pytest.raises(ValueError, match="TotalCharges"):
        engine.predict_risk(make_frame(tenure=6, TotalCharges=" "))


def test_unsupported_category_is_rejected(engine):
    with pytest.raises(ValueError, match="unsupported values"):
        engine.predict_risk(make_frame(Contract="Three year"))


def test_raw_telco_csv_scores_without_errors(engine):
    raw = pd.read_csv("data/churn_data.csv")
    result = engine.predict_risk(raw)
    assert len(result) == len(raw)
    assert result["churn_probability"].between(0.0, 1.0).all()


def test_risk_levels_follow_the_shared_cutoffs(engine):
    raw = pd.read_csv("data/churn_data.csv").head(300)
    result = engine.predict_risk(raw)
    probs = result["churn_probability"]
    high = result["risk_level"] == "High Risk"
    medium = result["risk_level"] == "Medium Risk"
    low = result["risk_level"] == "Low Risk"
    assert (probs[high] >= HIGH_RISK_CUTOFF).all()
    assert ((probs[medium] >= MEDIUM_RISK_CUTOFF) & (probs[medium] < HIGH_RISK_CUTOFF)).all()
    assert (probs[low] < MEDIUM_RISK_CUTOFF).all()