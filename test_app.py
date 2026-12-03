"""Automated pytest verification suite for Spotify Retention AI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app import FEATURE_COLUMNS, PRESET_PERSONAS, create_app

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "churn_model.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"


@pytest.fixture(scope="module")
def client():
    """Provide a Flask test client backed by exported model artifacts."""
    flask_app = create_app(model_path=MODEL_PATH, metadata_path=METADATA_PATH)
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def test_artifacts_exist():
    assert MODEL_PATH.exists(), "churn_model.joblib must exist before testing."
    assert METADATA_PATH.exists(), "model_metadata.json must exist before testing."


def test_metadata_integrity():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    insights = metadata["dataset_insights"]
    assert insights["total_rows"] == 8000
    assert insights["retained_count"] == 5929
    assert insights["churned_count"] == 2071
    assert len(metadata["model_benchmarks"]) == 5
    assert len(metadata["feature_importances"]) == 10
    assert metadata["feature_columns"] == FEATURE_COLUMNS


def test_pipeline_direct_inference():
    pipeline = joblib.load(MODEL_PATH)
    sample_df = pd.DataFrame([PRESET_PERSONAS[0]["features"]], columns=FEATURE_COLUMNS)
    probs = pipeline.predict_proba(sample_df)
    preds = pipeline.predict(sample_df)
    assert probs.shape == (1, 2)
    assert 0.0 <= float(probs[0, 1]) <= 1.0
    assert math.isclose(float(probs[0, 0] + probs[0, 1]), 1.0, rel_tol=1e-6)
    assert int(preds[0]) in (0, 1)


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["dataset_rows"] == 8000


def test_index_route(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Spotify Retention AI" in html
    assert "Listener Churn Simulator" in html
    assert "Model Benchmark Comparison" in html


def test_insights_and_personas_endpoints(client):
    insights_resp = client.get("/api/insights")
    assert insights_resp.status_code == 200
    insights_data = insights_resp.get_json()
    assert len(insights_data["model_benchmarks"]) == 5
    assert len(insights_data["feature_importances"]) == 10

    personas_resp = client.get("/api/personas")
    assert personas_resp.status_code == 200
    personas_data = personas_resp.get_json()
    assert len(personas_data["personas"]) == 4


@pytest.mark.parametrize("persona", PRESET_PERSONAS, ids=[p["id"] for p in PRESET_PERSONAS])
def test_predict_all_preset_personas(client, persona):
    resp = client.post("/predict", json=persona["features"])
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["prediction"] in (0, 1)
    assert data["label"] in ("Likely to Churn", "Likely to Retain")
    assert data["risk_tier"] in ("Low Risk", "Moderate Risk", "High Risk")
    assert math.isclose(
        data["churn_probability"] + data["retention_probability"], 100.0, abs_tol=0.05
    )
    assert len(data["driver_signals"]) >= 1
    assert len(data["retention_recommendations"]) >= 1


def test_predict_form_encoded_submission(client):
    payload = {k: str(v) for k, v in PRESET_PERSONAS[1]["features"].items()}
    resp = client.post("/predict", data=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert "churn_probability" in data


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"gender": "Female"},
        {**PRESET_PERSONAS[0]["features"], "subscription_type": "Enterprise"},
        {**PRESET_PERSONAS[0]["features"], "country": "ZZ"},
        {**PRESET_PERSONAS[0]["features"], "skip_rate": 1.45},
        {**PRESET_PERSONAS[0]["features"], "age": 5},
        {**PRESET_PERSONAS[0]["features"], "listening_time": "invalid"},
    ],
)
def test_predict_validation_errors(client, bad_payload):
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data
