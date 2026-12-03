"""Programmatic checks for the bank campaign artifact, models and UI contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)

from bank_features import matrix, predict_bundle, raw_row

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = json.loads((ROOT / "artifacts" / "bank_benchmarks.json").read_text(encoding="utf-8"))
SCHEMA = json.loads((ROOT / "models" / "feature_schema.json").read_text(encoding="utf-8"))
OOF = np.load(ROOT / "artifacts" / "oof_predictions.npz")
TOLERANCE = 1e-6
MODES = ["pre_call", "post_call"]
MODELS = ["logistic", "random_forest", "xgboost", "lightgbm", "catboost"]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for index in range(bins):
        mask = bucket == index
        if np.any(mask):
            total += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def recompute(y: np.ndarray, p: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": ece(y, p),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "predicted_positive": int(pred.sum()),
    }


def walk(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)
    else:
        yield node


def test_artifact_has_no_null_or_non_finite_values():
    values = list(walk(ARTIFACT))
    assert values
    assert all(value is not None for value in values)
    for value in values:
        if isinstance(value, float):
            assert np.isfinite(value)


def test_dataset_hash_shape_and_original_encoding():
    data_path = ROOT / ARTIFACT["dataset"]["path"]
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == ARTIFACT["dataset"]["sha256"]
    frame = pd.read_csv(data_path)
    assert len(frame) == ARTIFACT["dataset"]["rows"] == 45211
    assert frame.isna().sum().sum() == 0
    assert int((frame["subscribe"] == "yes").sum()) == 5289
    original = pd.read_csv(ROOT / "data" / "x_train.csv").iloc[:, 1:]
    assert list(original.columns) == ARTIFACT["feature_engineering"]["post_call_features"]
    assert ARTIFACT["feature_engineering"]["pre_call_features"] == [
        column for column in original.columns if column != "duration"
    ]


def test_oof_predictions_cover_every_row_once():
    y = OOF["y"].astype(int)
    fold = OOF["fold"].astype(int)
    assert len(y) == len(fold) == 45211
    assert set(fold.tolist()) == set(range(5))
    assert np.bincount(fold).sum() == len(y)
    assert set(np.unique(y).tolist()) == {0, 1}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", MODELS)
def test_every_fold_metric_recomputes_from_exported_predictions(mode: str, model: str):
    y_all = OOF["y"].astype(int)
    fold_all = OOF["fold"].astype(int)
    calibration_keys = [("metrics", "isotonic"), ("raw_metrics", "raw")]
    if model == "logistic":
        calibration_keys.append(("platt_metrics", "platt"))
    for metric_key, suffix in calibration_keys:
        p_all = OOF[f"{mode}__{model}__{suffix}"].astype(float)
        assert not np.isnan(p_all).any()
        for fold in range(5):
            mask = fold_all == fold
            expected = recompute(y_all[mask], p_all[mask])
            saved = ARTIFACT["models"][mode][model]["folds"][fold][metric_key]
            for key, value in expected.items():
                if isinstance(value, int):
                    assert value == saved[key], (mode, model, fold, key)
                else:
                    assert abs(value - saved[key]) < TOLERANCE, (mode, model, fold, key, value, saved[key])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", MODELS)
def test_summaries_are_fold_means(mode: str, model: str):
    block = ARTIFACT["models"][mode][model]
    for key in ["roc_auc", "pr_auc", "brier", "ece", "f1"]:
        values = np.asarray([fold["metrics"][key] for fold in block["folds"]], dtype=float)
        assert abs(values.mean() - block["summary"][key]["mean"]) < TOLERANCE
        assert abs(values.std(ddof=1) - block["summary"][key]["std"]) < TOLERANCE


def test_leaderboard_is_sorted_and_matches_summaries():
    for mode in MODES:
        rows = ARTIFACT["leaderboard"][mode]
        assert [row["model"] for row in rows] == sorted(
            MODELS, key=lambda name: (-ARTIFACT["models"][mode][name]["summary"]["pr_auc"]["mean"],
                                      ARTIFACT["models"][mode][name]["summary"]["brier"]["mean"])
        )
        for row in rows:
            assert abs(row["pr_auc"] - ARTIFACT["models"][mode][row["model"]]["summary"]["pr_auc"]["mean"]) < TOLERANCE


def test_leakage_comparison_is_arithmetically_consistent():
    leakage = ARTIFACT["leakage"]
    assert leakage["post_call"]["metrics"]["roc_auc"]["mean"] > leakage["pre_call"]["metrics"]["roc_auc"]["mean"]
    assert abs(leakage["delta_best_roc_auc"] -
               (leakage["post_call"]["metrics"]["roc_auc"]["mean"] -
                leakage["pre_call"]["metrics"]["roc_auc"]["mean"])) < TOLERANCE
    assert abs(leakage["delta_best_pr_auc"] -
               (leakage["post_call"]["metrics"]["pr_auc"]["mean"] -
                leakage["pre_call"]["metrics"]["pr_auc"]["mean"])) < TOLERANCE
    paired = leakage["paired"]
    assert paired["model"] == "logistic"
    assert abs(paired["delta_roc_auc"] -
               (paired["post_call"]["roc_auc"]["mean"] - paired["pre_call"]["roc_auc"]["mean"])) < TOLERANCE
    assert abs(paired["delta_pr_auc"] -
               (paired["post_call"]["pr_auc"]["mean"] - paired["pre_call"]["pr_auc"]["mean"])) < TOLERANCE
    assert 0.0 <= leakage["duration_only"]["roc_auc"] <= 1.0


@pytest.mark.parametrize("mode", MODES)
def test_calibration_bins_and_threshold_curves_are_consistent(mode: str):
    logistic = OOF[f"{mode}__logistic__isotonic"].astype(float)
    y = OOF["y"].astype(int)
    rows = ARTIFACT["business"][mode]["thresholds"]
    assert len(rows) == 99
    for target in [0.05, 0.25, 0.50, 0.80]:
        row = min(rows, key=lambda item: abs(item["threshold"] - target))
        selected = logistic >= row["threshold"]
        assert int(selected.sum()) == row["calls"]
        assert int(((selected == 1) & (y == 1)).sum()) == row["tp"]
        expected_net = row["tp"] * ARTIFACT["business"][mode]["default_profit"] - row["calls"] * ARTIFACT["business"][mode]["default_cost"]
        assert abs(row["net"] - expected_net) < 1e-6
    bins = ARTIFACT["calibration"][mode]["isotonic"]
    assert sum(row["count"] for row in bins) == len(y)


@pytest.mark.parametrize("mode", MODES)
def test_gains_recompute_from_ranked_predictions(mode: str):
    p = OOF[f"{mode}__logistic__isotonic"].astype(float)
    y = OOF["y"].astype(int)
    order = np.argsort(-p)
    y_sorted = y[order]
    for row in ARTIFACT["business"][mode]["deciles"]:
        end = int(round(len(y) * row["decile"] / 10))
        assert int(y_sorted[:end].sum()) == row["conversions"]
        assert row["calls"] == end
        assert abs(row["alift"] - row["lift"]) < TOLERANCE


@pytest.mark.parametrize("mode", MODES)
def test_shap_contract_and_live_bundle(mode: str):
    bundle = joblib.load(ROOT / ARTIFACT["deployment"]["files"][mode])
    row = raw_row(age=42, job="management", marital="married", education="tertiary",
                  default="no", balance=1200, housing="yes", loan="no", contact="cellular",
                  day=15, month="may", campaign=2, pdays=-1, previous=0, poutcome="unknown",
                  duration=180 if mode == "post_call" else None)
    prediction = predict_bundle(bundle, row)
    assert 0.0 <= prediction["probability"] <= 1.0
    assert abs(prediction["base_log_odds"] + sum(prediction["contributions"]) - prediction["log_odds"]) < 1e-9
    assert ARTIFACT["shap"][mode]["additivity_max_abs"] < 1e-6
    assert len(ARTIFACT["shap"][mode]["global"]) == len(SCHEMA["modes"][mode]["feature_names"])
    assert ARTIFACT["deployment"]["model_sha256"][mode] == hashlib.sha256(
        (ROOT / ARTIFACT["deployment"]["files"][mode]).read_bytes()
    ).hexdigest()


def test_outlier_audit_is_fold_local():
    for mode in MODES:
        block = ARTIFACT["outliers"][mode]
        assert block["chosen"] == "winsor"
        assert block["selection"] == "fixed before test scoring"
        for method in ["none", "winsor", "iqr", "iforest"]:
            for fold in block[method]["folds"]:
                assert fold["fit_scope"].startswith("inner training CV")
                assert 0 < fold["n_train"] < 45211
                assert 0 < fold["n_valid"] < fold["n_train"]
                assert fold["removed_rows"] >= 0
                assert fold["capped_rows"] >= 0
        chosen = block[block["chosen"]]
        assert chosen["summary"]["pr_auc"]["mean"] > 0.0
    for mode in MODES:
        assert ARTIFACT["outlier_distributions"][mode]["method"] == "winsor"
        assert "full-file" in ARTIFACT["outlier_distributions"][mode]["scope"]
        variables = ARTIFACT["outlier_distributions"][mode]["variables"]
        for name in variables:
            assert sum(variables[name]["before_counts"]) == 45211
            assert sum(variables[name]["after_counts"]) == 45211


def test_exported_curves_recompute_from_oof():
    y = OOF["y"].astype(int)
    for mode in MODES:
        curve = ARTIFACT["curves"][mode]
        best = curve["best_model"]
        p = OOF[f"{mode}__{best}__isotonic"].astype(float)
        assert abs(curve["roc"]["auc"] - roc_auc_score(y, p)) < TOLERANCE
        assert abs(curve["pr"]["average_precision"] - average_precision_score(y, p)) < TOLERANCE
        assert len(curve["roc"]["fpr"]) == len(curve["roc"]["tpr"])
        assert len(curve["pr"]["precision"]) == len(curve["pr"]["recall"])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("calibration", ["raw", "platt", "isotonic"])
def test_exported_calibration_bins_recompute(mode: str, calibration: str):
    y = OOF["y"].astype(int)
    p = OOF[f"{mode}__logistic__{calibration}"].astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    bucket = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    saved = ARTIFACT["calibration"][mode][calibration]
    for index, row in enumerate(saved):
        mask = bucket == index
        assert int(mask.sum()) == row["count"]
        if row["count"]:
            assert abs(float(p[mask].mean()) - row["mean_probability"]) < TOLERANCE
            assert abs(float(y[mask].mean()) - row["observed_rate"]) < TOLERANCE


@pytest.mark.parametrize("mode", MODES)
def test_global_linear_shap_matches_live_bundle(mode: str):
    bundle = joblib.load(ROOT / ARTIFACT["deployment"]["files"][mode])
    frame = pd.read_csv(ROOT / "data" / "Bank_Portugal.csv")
    encoded = matrix(frame, bundle["spec"], bundle["bounds"])
    z = bundle["pipeline"].named_steps["scale"].transform(encoded)
    values = np.abs(z * bundle["pipeline"].named_steps["classifier"].coef_[0]).mean(axis=0)
    saved = {row["feature"]: row["mean_abs_shap"] for row in ARTIFACT["shap"][mode]["global"]}
    for feature, value in zip(bundle["spec"].feature_names, values):
        assert abs(float(value) - saved[feature]) < TOLERANCE


def test_data_paths_are_independent_of_working_directory(monkeypatch, tmp_path):
    from bank_features import load_raw

    monkeypatch.chdir(tmp_path)
    frame = load_raw()
    assert len(frame) == 45211


def test_ui_contract_and_forbidden_patterns():
    slash = "/" * 2
    middle_dot = chr(0x00B7)
    forbidden = ["del" + "ve", "lever" + "age", "rob" + "ust", "sea" + "mless", "har" + "ness",
                 "cutting" + "-edge", "elev" + "ate"]
    names = ["app.py", "EDA_model.py", "ML_model.py", "ui.py", "bank_features.py", "README.md"]
    for name in names:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert slash not in text, name
        assert middle_dot not in text, name
        assert chr(0x25CF) not in text, name
        for word in forbidden:
            assert word not in text.lower(), (name, word)
    css = (ROOT / "ui.py").read_text(encoding="utf-8")
    assert "border-radius: 50%" not in css


def test_wcag_contrast_for_palette():
    def luminance(value: str) -> float:
        raw = value.lstrip("#")
        channels = [int(raw[index:index + 2], 16) / 255 for index in (0, 2, 4)]
        channels = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
                    for channel in channels]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    def ratio(foreground: str, background: str) -> float:
        high, low = sorted([luminance(foreground), luminance(background)], reverse=True)
        return (high + 0.05) / (low + 0.05)

    for foreground in ["#E8EEF6", "#94A6BB", "#22D3EE", "#10B981", "#F59E0B"]:
        for background in ["#07090D", "#0D1219", "#131B26"]:
            assert ratio(foreground, background) >= 4.5


def test_heroku_stack_is_lean():
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.12"
    assert not (ROOT / "runtime.txt").exists()
    assert "$PORT" in (ROOT / "Procfile").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for banned in ["torch", "cuda", "xgboost", "optuna", "lightgbm", "catboost", "shap"]:
        assert banned not in requirements
