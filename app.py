"""Flask backend for Spotify User Churn & Subscription Retention Prediction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

FEATURE_COLUMNS = [
    "gender",
    "country",
    "subscription_type",
    "device_type",
    "age",
    "listening_time",
    "songs_played_per_day",
    "skip_rate",
    "ads_listened_per_week",
    "offline_listening",
]

PRESET_PERSONAS: list[dict[str, Any]] = [
    {
        "id": "free_ad_fatigued",
        "name": "Ad-Heavy Free Listener",
        "subtitle": "Free tier • 29 ads/wk • Mobile",
        "badge": "High Churn Risk",
        "features": {
            "gender": "Male",
            "country": "US",
            "subscription_type": "Free",
            "device_type": "Mobile",
            "age": 53,
            "listening_time": 15,
            "songs_played_per_day": 26,
            "skip_rate": 0.02,
            "ads_listened_per_week": 29,
            "offline_listening": 0,
        },
    },
    {
        "id": "student_borderline",
        "name": "Borderline Student User",
        "subtitle": "Student tier • 198 min/day • Desktop",
        "badge": "Moderate Risk",
        "features": {
            "gender": "Male",
            "country": "FR",
            "subscription_type": "Student",
            "device_type": "Desktop",
            "age": 48,
            "listening_time": 198,
            "songs_played_per_day": 63,
            "skip_rate": 0.23,
            "ads_listened_per_week": 0,
            "offline_listening": 1,
        },
    },
    {
        "id": "family_web_member",
        "name": "Active Family Web Member",
        "subtitle": "Family tier • 97 songs/day • Web",
        "badge": "Low-Moderate Risk",
        "features": {
            "gender": "Male",
            "country": "CA",
            "subscription_type": "Family",
            "device_type": "Web",
            "age": 44,
            "listening_time": 134,
            "songs_played_per_day": 97,
            "skip_rate": 0.42,
            "ads_listened_per_week": 0,
            "offline_listening": 1,
        },
    },
    {
        "id": "premium_loyalist",
        "name": "Loyal Premium Streamer",
        "subtitle": "Premium tier • 0% skip • Desktop",
        "badge": "High Retention",
        "features": {
            "gender": "Female",
            "country": "IN",
            "subscription_type": "Premium",
            "device_type": "Desktop",
            "age": 24,
            "listening_time": 17,
            "songs_played_per_day": 88,
            "skip_rate": 0.0,
            "ads_listened_per_week": 0,
            "offline_listening": 1,
        },
    },
]

FEATURE_LABELS: dict[str, str] = {
    "listening_time": "Daily Listening Time",
    "skip_rate": "Track Skip Rate",
    "gender": "Gender Segment",
    "songs_played_per_day": "Songs Played / Day",
    "ads_listened_per_week": "Weekly Ads Heard",
    "subscription_type": "Subscription Plan",
    "age": "Listener Age",
    "offline_listening": "Offline Mode",
    "device_type": "Primary Device",
    "country": "Market / Country",
}


def load_artifacts(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the serialized scikit-learn pipeline and metadata JSON."""
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python train_model.py` first."
        )
    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def validate_payload(
    raw_data: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate and coerce incoming prediction fields against dataset constraints."""
    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    categorical_options = metadata["dataset_insights"]["categorical_options"]
    for col in ["gender", "country", "subscription_type", "device_type"]:
        val = raw_data.get(col)
        if val is None or str(val).strip() == "":
            errors.append(f"Missing required field: '{col}'.")
            continue
        val_str = str(val).strip()
        allowed = categorical_options[col]
        if val_str not in allowed:
            errors.append(
                f"Invalid value '{val_str}' for '{col}'. Allowed: {', '.join(allowed)}."
            )
            continue
        cleaned[col] = val_str

    numeric_bounds = {
        "age": (13, 100, int),
        "listening_time": (0, 1440, int),
        "songs_played_per_day": (0, 500, int),
        "skip_rate": (0.0, 1.0, float),
        "ads_listened_per_week": (0, 200, int),
        "offline_listening": (0, 1, int),
    }

    for col, (low, high, caster) in numeric_bounds.items():
        val = raw_data.get(col)
        if val is None or str(val).strip() == "":
            errors.append(f"Missing required field: '{col}'.")
            continue
        try:
            num = float(val)
            if caster is int:
                if not num.is_integer():
                    errors.append(f"Field '{col}' must be an integer.")
                    continue
                coerced: int | float = int(num)
            else:
                coerced = round(num, 4)
        except (TypeError, ValueError):
            errors.append(f"Field '{col}' must be numeric.")
            continue

        if coerced < low or coerced > high:
            errors.append(
                f"Field '{col}' must be between {low} and {high} (got {coerced})."
            )
            continue
        cleaned[col] = coerced

    if errors:
        return None, errors
    return cleaned, []


def classify_risk_tier(churn_pct: float) -> str:
    """Map balanced churn probability percentage to an actionable risk band."""
    if churn_pct >= 60.0:
        return "High Risk"
    if churn_pct >= 42.0:
        return "Moderate Risk"
    return "Low Risk"


def build_retention_insights(
    user_features: dict[str, Any],
    churn_pct: float,
    metadata: dict[str, Any],
) -> tuple[list[dict[str, str]], list[str]]:
    """Generate explainable behavioral signals and tailored retention actions."""
    stats = metadata["dataset_insights"]["numeric_stats"]
    signals: list[dict[str, str]] = []
    recommendations: list[str] = []

    skip_rate = float(user_features["skip_rate"])
    listening_time = int(user_features["listening_time"])
    songs = int(user_features["songs_played_per_day"])
    ads = int(user_features["ads_listened_per_week"])
    tier = user_features["subscription_type"]
    offline = int(user_features["offline_listening"])

    if skip_rate >= 0.40:
        signals.append(
            {
                "metric": "Skip Rate",
                "status": "warning",
                "detail": f"{skip_rate:.2f} exceeds dataset average ({stats['skip_rate']['mean']:.2f}), signaling playlist fatigue.",
            }
        )
        recommendations.append(
            "Trigger personalized Discover Weekly & Daily Mix refresh to lower track skip friction."
        )
    elif skip_rate <= 0.15:
        signals.append(
            {
                "metric": "Skip Rate",
                "status": "positive",
                "detail": f"Low skip rate ({skip_rate:.2f}) indicates strong recommendation fit.",
            }
        )

    if listening_time < 60:
        signals.append(
            {
                "metric": "Listening Time",
                "status": "warning",
                "detail": f"{listening_time} min/day is well below the {stats['listening_time']['mean']:.0f} min/day platform average.",
            }
        )
        recommendations.append(
            "Launch a 7-day re-engagement push highlighting curated podcasts & mood mixes."
        )
    elif listening_time >= 180:
        signals.append(
            {
                "metric": "Listening Time",
                "status": "positive",
                "detail": f"High daily engagement ({listening_time} min/day) anchors habit retention.",
            }
        )

    if tier == "Free" and ads >= 20:
        signals.append(
            {
                "metric": "Ad Load",
                "status": "warning",
                "detail": f"{ads} ads/week creates ad fatigue on the Free tier.",
            }
        )
        recommendations.append(
            "Offer a 30-day Premium Trial or 50% off 3-month upgrade to remove ad interruptions."
        )

    if offline == 0 and tier != "Free":
        signals.append(
            {
                "metric": "Offline Mode",
                "status": "warning",
                "detail": "Offline downloads are unused despite paid plan eligibility.",
            }
        )
        recommendations.append(
            "Promote one-tap Offline Backup playlists inside the mobile app."
        )

    if songs >= 70:
        signals.append(
            {
                "metric": "Daily Track Volume",
                "status": "positive",
                "detail": f"{songs} songs/day puts this listener in the upper engagement quartile.",
            }
        )

    if not signals:
        signals.append(
            {
                "metric": "Baseline Profile",
                "status": "neutral",
                "detail": "Listening cadence is close to the platform median across core metrics.",
            }
        )

    if not recommendations:
        if churn_pct >= 50.0:
            recommendations.append(
                f"Enroll {tier} listener in proactive retention check-in with tailored playlist curation."
            )
        else:
            recommendations.append(
                f"Maintain current {tier} engagement with loyalty milestones and annual Wrapped previews."
            )

    return signals, recommendations


def create_app(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> Flask:
    """Flask application factory."""
    app = Flask(__name__)
    pipeline, metadata = load_artifacts(model_path=model_path, metadata_path=metadata_path)

    @app.get("/")
    def index() -> str:
        enriched_importances = [
            {
                **item,
                "label": FEATURE_LABELS.get(item["feature"], item["feature"]),
            }
            for item in metadata["feature_importances"]
        ]
        return render_template(
            "index.html",
            metadata=metadata,
            feature_importances=enriched_importances,
            personas=PRESET_PERSONAS,
            categorical_options=metadata["dataset_insights"]["categorical_options"],
            numeric_stats=metadata["dataset_insights"]["numeric_stats"],
        )

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "best_model": metadata["best_model"]["name"],
                "dataset_rows": metadata["dataset_insights"]["total_rows"],
            }
        )

    @app.get("/api/insights")
    def api_insights():
        return jsonify(
            {
                "best_model": metadata["best_model"],
                "model_benchmarks": metadata["model_benchmarks"],
                "feature_importances": [
                    {
                        **item,
                        "label": FEATURE_LABELS.get(item["feature"], item["feature"]),
                    }
                    for item in metadata["feature_importances"]
                ],
                "dataset_insights": metadata["dataset_insights"],
                "imbalance_strategy": metadata["imbalance_strategy"],
            }
        )

    @app.get("/api/personas")
    def api_personas():
        return jsonify({"personas": PRESET_PERSONAS})

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            payload = request.form.to_dict()

        if not isinstance(payload, dict) or not payload:
            return (
                jsonify({"error": "Request body must be non-empty JSON or form data."}),
                400,
            )

        cleaned, errors = validate_payload(payload, metadata)
        if errors or cleaned is None:
            return jsonify({"error": "Validation failed.", "details": errors}), 400

        input_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
        churn_prob = float(pipeline.predict_proba(input_df)[0, 1])
        churn_pct = round(churn_prob * 100, 2)
        retention_pct = round(100.0 - churn_pct, 2)

        threshold = float(metadata.get("default_threshold", 0.50))
        prediction = int(churn_prob >= threshold)
        label = "Likely to Churn" if prediction == 1 else "Likely to Retain"
        risk_tier = classify_risk_tier(churn_pct)

        signals, recommendations = build_retention_insights(cleaned, churn_pct, metadata)

        return jsonify(
            {
                "prediction": prediction,
                "label": label,
                "risk_tier": risk_tier,
                "churn_probability": churn_pct,
                "retention_probability": retention_pct,
                "threshold_used": round(threshold * 100, 1),
                "model_name": metadata["best_model"]["name"],
                "driver_signals": signals,
                "retention_recommendations": recommendations,
                "input_summary": cleaned,
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
