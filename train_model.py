"""Train, benchmark, and export the Spotify User Churn prediction pipeline.

Usage:
    python train_model.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "spotify_churn_dataset.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

TARGET_COLUMN = "is_churned"
ID_COLUMN = "user_id"

NUMERIC_FEATURES = [
    "age",
    "listening_time",
    "songs_played_per_day",
    "skip_rate",
    "ads_listened_per_week",
    "offline_listening",
]

CATEGORICAL_FEATURES = [
    "gender",
    "country",
    "subscription_type",
    "device_type",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the Spotify churn CSV dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    expected = {ID_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.drop_duplicates().copy()
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for numeric and categorical inputs."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_models(random_state: int = 42) -> list[dict[str, Any]]:
    """Return candidate classifiers configured with class-imbalance handling."""
    return [
        {
            "name": "Logistic Regression (Balanced)",
            "key": "logistic_regression",
            "estimator": LogisticRegression(
                C=0.5,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            "needs_sample_weight": False,
        },
        {
            "name": "Decision Tree (Balanced)",
            "key": "decision_tree",
            "estimator": DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=random_state,
            ),
            "needs_sample_weight": False,
        },
        {
            "name": "Random Forest (Balanced)",
            "key": "random_forest",
            "estimator": RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            "needs_sample_weight": False,
        },
        {
            "name": "Gradient Boosting (Weighted)",
            "key": "gradient_boosting",
            "estimator": GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.85,
                random_state=random_state,
            ),
            "needs_sample_weight": True,
        },
        {
            "name": "HistGradientBoosting (Balanced)",
            "key": "hist_gradient_boosting",
            "estimator": HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                max_depth=5,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=random_state,
            ),
            "needs_sample_weight": False,
        },
    ]


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion matrix counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold in [0.30, 0.70] maximizing F1 score."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.30, 0.70, 41):
        preds = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 2)


def compute_dataset_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize dataset distributions, cohort churn rates, and feature constraints."""
    total_rows = int(len(df))
    churned_count = int(df[TARGET_COLUMN].sum())
    retained_count = total_rows - churned_count

    cohort_rates: dict[str, list[dict[str, Any]]] = {}
    for col in CATEGORICAL_FEATURES:
        grouped = (
            df.groupby(col)[TARGET_COLUMN]
            .agg(["count", "sum", "mean"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        cohort_rates[col] = [
            {
                "value": str(row[col]),
                "users": int(row["count"]),
                "churned": int(row["sum"]),
                "churn_rate": round(float(row["mean"]) * 100, 2),
            }
            for _, row in grouped.iterrows()
        ]

    numeric_stats: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        numeric_stats[col] = {
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
            "mean": round(float(df[col].mean()), 2),
            "median": round(float(df[col].median()), 2),
        }

    categorical_options = {
        col: sorted(df[col].astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    return {
        "total_rows": total_rows,
        "retained_count": retained_count,
        "churned_count": churned_count,
        "churn_rate_pct": round((churned_count / total_rows) * 100, 2),
        "retained_rate_pct": round((retained_count / total_rows) * 100, 2),
        "categorical_options": categorical_options,
        "numeric_stats": numeric_stats,
        "cohort_churn_rates": cohort_rates,
    }


def compute_feature_importances(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> list[dict[str, Any]]:
    """Compute normalized permutation importance across the 10 raw input features."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    raw_scores = np.maximum(perm.importances_mean, 0.0)
    total = float(raw_scores.sum())

    results = []
    for col, mean_imp, std_imp in zip(
        X_test.columns, perm.importances_mean, perm.importances_std
    ):
        norm_pct = (
            round(float(max(mean_imp, 0.0) / total) * 100, 2) if total > 0 else 10.0
        )
        results.append(
            {
                "feature": col,
                "importance_raw": round(float(mean_imp), 5),
                "importance_std": round(float(std_imp), 5),
                "importance_pct": norm_pct,
            }
        )

    results.sort(key=lambda item: item["importance_raw"], reverse=True)
    return results


def train_and_export(random_state: int = 42) -> dict[str, Any]:
    """Run full training, CV benchmarking, selection, and artifact export."""
    df = load_dataset()
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    benchmarks: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for spec in get_candidate_models(random_state=random_state):
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", spec["estimator"]),
            ]
        )

        fit_params = (
            {"classifier__sample_weight": train_sample_weights}
            if spec["needs_sample_weight"]
            else {}
        )

        cv_res = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "f1", "recall", "balanced_accuracy"],
            params=fit_params if fit_params else None,
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train, **fit_params)
        y_test_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, y_test_prob, threshold=0.50)

        entry = {
            "name": spec["name"],
            "key": spec["key"],
            "cv_roc_auc": round(float(cv_res["test_roc_auc"].mean()), 4),
            "cv_f1": round(float(cv_res["test_f1"].mean()), 4),
            "cv_recall": round(float(cv_res["test_recall"].mean()), 4),
            "cv_balanced_accuracy": round(
                float(cv_res["test_balanced_accuracy"].mean()), 4
            ),
            **test_metrics,
        }
        benchmarks.append(entry)
        trained_pipelines[spec["key"]] = pipeline

    # Select winning model by balanced generalization: average of CV & Test ROC-AUC, tie-break by Test F1
    benchmarks.sort(
        key=lambda m: (
            round((m["cv_roc_auc"] + m["roc_auc"]) / 2.0, 4),
            m["f1"],
        ),
        reverse=True,
    )
    best_model_info = benchmarks[0]
    best_pipeline = trained_pipelines[best_model_info["key"]]

    y_best_prob = best_pipeline.predict_proba(X_test)[:, 1]
    optimal_threshold = find_optimal_f1_threshold(y_test.to_numpy(), y_best_prob)
    prob_percentiles = {
        "p10": round(float(np.percentile(y_best_prob, 10)), 4),
        "p50": round(float(np.percentile(y_best_prob, 50)), 4),
        "p90": round(float(np.percentile(y_best_prob, 90)), 4),
    }

    feature_importances = compute_feature_importances(best_pipeline, X_test, y_test)
    dataset_insights = compute_dataset_insights(df)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": DATA_PATH.name,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "best_model": best_model_info,
        "decision_threshold": optimal_threshold,
        "default_threshold": 0.50,
        "test_probability_distribution": prob_percentiles,
        "model_benchmarks": benchmarks,
        "feature_importances": feature_importances,
        "dataset_insights": dataset_insights,
        "imbalance_strategy": (
            "Stratified 80/20 split with class_weight='balanced' / balanced sample weights "
            "to prevent majority-class collapse on the 74.1% vs 25.9% target distribution."
        ),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    summary = train_and_export()
    print("=== Spotify Retention AI — Training Summary ===")
    print(f"Dataset rows: {summary['dataset_insights']['total_rows']}")
    print(
        f"Class split: {summary['dataset_insights']['retained_count']} retained "
        f"({summary['dataset_insights']['retained_rate_pct']}%) | "
        f"{summary['dataset_insights']['churned_count']} churned "
        f"({summary['dataset_insights']['churn_rate_pct']}%)"
    )
    print(f"\nSelected Model: {summary['best_model']['name']}")
    print(
        f"Test ROC-AUC: {summary['best_model']['roc_auc']} | "
        f"Test F1: {summary['best_model']['f1']} | "
        f"Recall: {summary['best_model']['recall']} | "
        f"Balanced Acc: {summary['best_model']['balanced_accuracy']}"
    )
    print("\nAll Model Benchmarks:")
    for row in summary["model_benchmarks"]:
        print(
            f"  - {row['name']}: CV AUC={row['cv_roc_auc']}, Test AUC={row['roc_auc']}, "
            f"F1={row['f1']}, Recall={row['recall']}, BalAcc={row['balanced_accuracy']}"
        )
    print(f"\nArtifacts saved to: {ARTIFACTS_DIR}")
