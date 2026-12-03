"""Deterministic feature engineering shared by training, tests and the app.

The original repository used ``pandas.get_dummies(..., drop_first=True)`` on the
raw columns.  That produced the 42-column matrix in ``data/x_train.csv``.  This
module keeps those exact columns, adds the pre-call view by removing
``duration``, and makes the outlier transform explicit so it can be fitted
inside a training fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Bank_Portugal.csv"
TARGET = "subscribe"
RAW_NUMERIC = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
RAW_CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]
RAW_FEATURES = [*RAW_NUMERIC, *RAW_CATEGORICAL]
MODES = ("pre_call", "post_call")
MODE_LABELS = {"pre_call": "Pre-call", "post_call": "Post-call"}
POSITIVE_LABEL = 1
CLASS_NAMES = ["no term deposit", "term deposit"]


@dataclass(frozen=True)
class FeatureSpec:
    mode: str
    feature_names: list[str]
    numeric_names: list[str]
    categorical_levels: dict[str, list[str]]
    original_columns: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "feature_names": self.feature_names,
            "numeric_names": self.numeric_names,
            "categorical_levels": self.categorical_levels,
            "original_columns": self.original_columns,
            "n_features": len(self.feature_names),
        }


def load_raw(path: Path | str = DATA) -> pd.DataFrame:
    return pd.read_csv(path)


def category_levels(frame: pd.DataFrame) -> dict[str, list[str]]:
    return {column: sorted(frame[column].dropna().astype(str).unique().tolist())
            for column in RAW_CATEGORICAL}


def engineer(frame: pd.DataFrame, mode: str, levels: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Return the original drop-first encoding for one view.

    ``frame`` may contain the target; it is ignored.  The pre-call view drops
    ``duration`` before encoding, which is the only difference between the two
    matrices.  Category levels are fixed from the supplied levels or the data
    so a single live row never changes the column order.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    levels = levels or category_levels(frame)
    working = frame.drop(columns=[TARGET], errors="ignore").copy()
    for column in RAW_CATEGORICAL:
        working[column] = working[column].astype(str)
    if mode == "pre_call":
        working = working.drop(columns=["duration"], errors="ignore")
    dummies = pd.get_dummies(working, columns=RAW_CATEGORICAL, drop_first=True, dtype=float)
    expected = [column for column in feature_names_for(mode, levels) if column in dummies.columns]
    return dummies.reindex(columns=expected, fill_value=0.0)


def feature_names_for(mode: str, levels: dict[str, list[str]]) -> list[str]:
    """Build the exact original column order without needing a data frame."""
    numeric = [column for column in RAW_NUMERIC if not (mode == "pre_call" and column == "duration")]
    names = list(numeric)
    for column in RAW_CATEGORICAL:
        # pandas drops the first sorted category and orders the remaining names
        for value in levels[column][1:]:
            names.append(f"{column}_{value}")
    return names


def build_spec(frame: pd.DataFrame, mode: str) -> FeatureSpec:
    levels = category_levels(frame)
    return FeatureSpec(
        mode=mode,
        feature_names=feature_names_for(mode, levels),
        numeric_names=[c for c in RAW_NUMERIC if not (mode == "pre_call" and c == "duration")],
        categorical_levels=levels,
        original_columns=[c for c in RAW_FEATURES if not (mode == "pre_call" and c == "duration")],
    )


def fit_bounds(frame: pd.DataFrame, method: str, numeric: list[str]) -> dict[str, Any]:
    """Fit an outlier transform on a training fold only."""
    if method == "none":
        return {"method": "none", "lower": {}, "upper": {}}
    if method == "winsor":
        lower = frame[numeric].quantile(0.01).to_dict()
        upper = frame[numeric].quantile(0.99).to_dict()
        return {"method": "winsor", "lower": lower, "upper": upper}
    if method == "iqr":
        q1 = frame[numeric].quantile(0.25)
        q3 = frame[numeric].quantile(0.75)
        spread = q3 - q1
        return {"method": "iqr", "lower": (q1 - 1.5 * spread).to_dict(),
                "upper": (q3 + 1.5 * spread).to_dict()}
    if method == "iforest":
        from sklearn.ensemble import IsolationForest

        detector = IsolationForest(n_estimators=160, contamination=0.01, random_state=42, n_jobs=-1)
        mask = detector.fit_predict(frame[numeric].to_numpy()) == 1
        return {"method": "iforest", "detector": detector, "keep_mask": mask}
    raise ValueError(f"unknown outlier method: {method}")


def apply_bounds(frame: pd.DataFrame, bounds: dict[str, Any], numeric: list[str]) -> pd.DataFrame:
    out = frame.copy()
    method = bounds["method"]
    if method in {"winsor", "iqr"}:
        for column in numeric:
            out[column] = out[column].clip(bounds["lower"][column], bounds["upper"][column])
    return out


def matrix(frame: pd.DataFrame, spec: FeatureSpec, bounds: dict[str, Any]) -> pd.DataFrame:
    encoded = engineer(frame, spec.mode, spec.categorical_levels)
    encoded = apply_bounds(encoded, bounds, spec.numeric_names)
    return encoded.reindex(columns=spec.feature_names, fill_value=0.0)


def raw_row(
    age: int,
    job: str,
    marital: str,
    education: str,
    default: str,
    balance: int,
    housing: str,
    loan: str,
    contact: str,
    day: int,
    month: str,
    campaign: int,
    pdays: int,
    previous: int,
    poutcome: str,
    duration: int | None = None,
) -> pd.DataFrame:
    row = {
        "age": float(age),
        "balance": float(balance),
        "day": float(day),
        "campaign": float(campaign),
        "pdays": float(pdays),
        "previous": float(previous),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "poutcome": poutcome,
    }
    if duration is not None:
        row["duration"] = float(duration)
    return pd.DataFrame([row])


def load_bundle(path: Path | str) -> dict[str, Any]:
    return joblib.load(path)


def predict_bundle(bundle: dict[str, Any], row: pd.DataFrame) -> dict[str, Any]:
    """Return calibrated probability, raw probability and exact linear drivers."""
    spec = bundle["spec"]
    encoded = matrix(row, spec, bundle["bounds"])
    pipeline = bundle["pipeline"]
    scaler = pipeline.named_steps["scale"]
    classifier = pipeline.named_steps["classifier"]
    z = scaler.transform(encoded)
    raw_probability = float(pipeline.predict_proba(encoded)[0, list(classifier.classes_).index(POSITIVE_LABEL)])
    probability = float(np.clip(bundle["calibrator"].predict([raw_probability])[0], 1e-6, 1.0 - 1e-6))
    coefficients = classifier.coef_[0]
    contributions = coefficients * z[0]
    base = float(classifier.intercept_[0])
    return {
        "probability": probability,
        "raw_probability": raw_probability,
        "base_log_odds": base,
        "log_odds": base + float(contributions.sum()),
        "contributions": contributions.tolist(),
        "feature_names": spec.feature_names,
        "encoded": encoded.iloc[0].tolist(),
        "bounds": bundle["bounds"],
    }


def model_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                                 log_loss, precision_score, recall_score, roc_auc_score)

    pred = (probability >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "ece": float(expected_calibration_error(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "predicted_positive": int(pred.sum()),
    }


def expected_calibration_error(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for index in range(bins):
        mask = bucket == index
        if np.any(mask):
            total += float(mask.mean()) * abs(float(probability[mask].mean()) - float(y_true[mask].mean()))
    return float(total)
