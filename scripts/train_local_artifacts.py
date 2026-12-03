"""Train the bank-campaign research artifacts and compact Heroku models.

The heavy work runs on the local RTX 5060 Ti.  Heroku only loads a small
scikit-learn logistic bundle, the feature schema and a JSON artifact.

Run with the local interpreter:
    D:/moaz.page/.venv/Scripts/python.exe scripts/train_local_artifacts.py
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import catboost
import joblib
import lightgbm
import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank_features import (CLASS_NAMES, DATA, MODE_LABELS, MODES, POSITIVE_LABEL,
                           RAW_CATEGORICAL, RAW_FEATURES, RAW_NUMERIC, TARGET,
                           apply_bounds, build_spec, category_levels, engineer,
                           expected_calibration_error, fit_bounds, load_raw,
                           matrix, predict_bundle)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ARTIFACTS = ROOT / "artifacts"
MODELS = ROOT / "models"
RANDOM_STATE = 42
N_SPLITS = 5
INNER_SPLITS = 3
N_TRIALS = 8
DEFAULT_COST = 5.0
DEFAULT_PROFIT = 100.0
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)
MODEL_ORDER = ["logistic", "random_forest", "xgboost", "lightgbm", "catboost"]
MODEL_LABELS = {
    "logistic": "Regularized logistic",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}
OUTLIER_METHODS = ["none", "winsor", "iqr", "iforest"]
OUTLIER_METHOD = "winsor"
GPU = {"device": "cuda", "proof": None}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    return expected_calibration_error(y, p, bins)


def metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": float(ece(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "predicted_positive": int(pred.sum()),
    }


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for index in range(bins):
        mask = bucket == index
        count = int(mask.sum())
        rows.append({
            "bin": index + 1,
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": count,
            "mean_probability": float(p[mask].mean()) if count else float((edges[index] + edges[index + 1]) / 2),
            "observed_rate": float(y[mask].mean()) if count else 0.0,
        })
    return rows


def summarize(records: list[dict], key: str = "metrics") -> dict[str, dict[str, float]]:
    names = [name for name in records[0][key] if isinstance(records[0][key][name], (int, float))]
    return {
        name: {
            "mean": float(np.mean([row[key][name] for row in records])),
            "std": float(np.std([row[key][name] for row in records], ddof=1)),
        }
        for name in names
    }


def make_logistic(c: float = 1.0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="lbfgs")),
    ])


def make_rf(depth: int | None = None, leaf: int = 1) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=260,
        max_depth=depth,
        min_samples_leaf=leaf,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def make_lgbm(leaves: int = 31) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=320,
        learning_rate=0.05,
        num_leaves=leaves,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def make_catboost() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=320,
        depth=6,
        learning_rate=0.055,
        loss_function="Logloss",
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def tune_model(name: str, x_train: pd.DataFrame, y_train: np.ndarray) -> Any:
    inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    if name == "logistic":
        search = GridSearchCV(
            make_logistic(),
            {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
            scoring="average_precision",
            cv=inner,
            n_jobs=-1,
            refit=True,
        )
        return search.fit(x_train, y_train).best_estimator_
    if name == "random_forest":
        search = RandomizedSearchCV(
            make_rf(),
            {"max_depth": [None, 12, 20], "min_samples_leaf": [1, 5, 20]},
            n_iter=6,
            scoring="average_precision",
            cv=inner,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        return search.fit(x_train, y_train).best_estimator_
    if name == "lightgbm":
        search = RandomizedSearchCV(
            make_lgbm(),
            {"num_leaves": [15, 31, 63], "min_child_samples": [10, 30]},
            n_iter=4,
            scoring="average_precision",
            cv=inner,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        return search.fit(x_train, y_train).best_estimator_
    if name == "catboost":
        return make_catboost().fit(x_train, y_train)
    if name == "xgboost":
        folds = list(inner.split(x_train, y_train))

        def objective(trial: optuna.Trial) -> float:
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.18, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "gamma": trial.suggest_float("gamma", 0.0, 3.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
            }
            scores = []
            for train_index, valid_index in folds:
                model = XGBClassifier(
                    **params,
                    n_estimators=320,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    device=GPU["device"],
                    n_jobs=1,
                    random_state=RANDOM_STATE,
                    verbosity=0,
                )
                model.fit(x_train.iloc[train_index], y_train[train_index])
                score = average_precision_score(
                    y_train[valid_index],
                    model.predict_proba(x_train.iloc[valid_index])[:, 1],
                )
                scores.append(score)
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
        best = XGBClassifier(
            **study.best_params,
            n_estimators=320,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device=GPU["device"],
            n_jobs=1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ).fit(x_train, y_train)
        return best
    raise ValueError(name)


def fit_calibrated(model, x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame,
                   method: str = "isotonic") -> np.ndarray:
    calibrated = CalibratedClassifierCV(
        estimator=clone(model),
        method=method,
        cv=StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        ensemble=False,
    ).fit(x_train, y_train)
    return calibrated.predict_proba(x_test)[:, 1]


def prepare_fold(frame: pd.DataFrame, train_index: np.ndarray, test_index: np.ndarray,
                 spec, method: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, dict]:
    train_raw = frame.iloc[train_index]
    test_raw = frame.iloc[test_index]
    y_train = (train_raw[TARGET] == "yes").to_numpy(dtype=int)
    y_test = (test_raw[TARGET] == "yes").to_numpy(dtype=int)
    x_train = engineer(train_raw, spec.mode, spec.categorical_levels)
    x_test = engineer(test_raw, spec.mode, spec.categorical_levels)
    bounds = fit_bounds(x_train, method, spec.numeric_names)
    capped = int((x_train[spec.numeric_names].round(10) !=
                  apply_bounds(x_train, bounds, spec.numeric_names)[spec.numeric_names].round(10)).any(axis=1).sum())
    x_train = apply_bounds(x_train, bounds, spec.numeric_names)
    x_test = apply_bounds(x_test, bounds, spec.numeric_names)
    removed = 0
    if method == "iforest":
        mask = bounds["keep_mask"]
        removed = int((~mask).sum())
        x_train = x_train.loc[mask]
        y_train = y_train[mask]
    info = {"method": method, "capped_rows": capped, "removed_rows": removed,
            "n_train": int(len(x_train)), "n_test": int(len(x_test)),
            "fit_scope": "outer training fold"}
    return x_train, y_train, x_test, y_test, info


def outlier_comparison(frame: pd.DataFrame, spec, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Compare methods inside each outer training fold, never on the outer test rows."""
    result = {}
    for method in OUTLIER_METHODS:
        records = []
        for fold, (train_index, _) in enumerate(folds):
            train_raw = frame.iloc[train_index]
            y_outer_train = (train_raw[TARGET] == "yes").to_numpy(dtype=int)
            inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            scores = []
            capped = []
            removed = []
            train_rows = []
            valid_rows = []
            for inner_train, inner_valid in inner.split(train_raw, y_outer_train):
                x_train, y_train, x_valid, y_valid, info = prepare_fold(
                    train_raw, inner_train, inner_valid, spec, method
                )
                model = make_logistic(1.0).fit(x_train, y_train)
                probability = model.predict_proba(x_valid)[:, 1]
                scores.append(metrics(y_valid, probability))
                capped.append(info["capped_rows"])
                removed.append(info["removed_rows"])
                train_rows.append(info["n_train"])
                valid_rows.append(info["n_test"])
            records.append({
                "fold": fold + 1,
                "fit_scope": "inner training CV within outer training fold",
                "capped_rows": float(np.mean(capped)),
                "removed_rows": float(np.mean(removed)),
                "n_train": float(np.mean(train_rows)),
                "n_valid": float(np.mean(valid_rows)),
                "metrics": {key: float(np.mean([score[key] for score in scores]))
                            for key in scores[0]},
            })
        result[method] = {"summary": summarize(records), "folds": records}
    result["chosen"] = OUTLIER_METHOD
    result["selection"] = "fixed before test scoring"
    result["rationale"] = ("Winsorization is fixed before the outer test folds are scored. The table is an "
                           "inner training-CV comparison; no outer test row chooses the handling.")
    return result


def threshold_curve(y: np.ndarray, p: np.ndarray, cost: float, profit: float) -> list[dict]:
    rows = []
    n = len(y)
    base_rate = float(y.mean())
    order = np.argsort(-p)
    for threshold in THRESHOLDS:
        selected = p >= threshold
        calls = int(selected.sum())
        tp = int(((selected == 1) & (y == 1)).sum())
        fp = calls - tp
        fn = int(y.sum()) - tp
        net = tp * profit - calls * cost
        rows.append({
            "threshold": float(threshold),
            "calls": calls,
            "target_share": float(calls / n),
            "target_decile": int(min(10, max(1, math.ceil(10 * calls / n)))) if calls else 0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(tp / calls) if calls else 0.0,
            "recall": float(tp / y.sum()) if y.sum() else 0.0,
            "response_rate": float(tp / calls) if calls else 0.0,
            "lift": float((tp / calls) / base_rate) if calls and base_rate else 0.0,
            "net": float(net),
        })
    return rows


def gains_curve(y: np.ndarray, p: np.ndarray, cost: float, profit: float) -> list[dict]:
    order = np.argsort(-p)
    y_sorted = y[order]
    n = len(y)
    positives = int(y.sum())
    rows = []
    cumulative_tp = 0
    for decile in range(1, 11):
        end = int(round(n * decile / 10))
        start = int(round(n * (decile - 1) / 10))
        block = y_sorted[start:end]
        cumulative_tp += int(block.sum())
        calls = end
        net = cumulative_tp * profit - calls * cost
        lift = float((cumulative_tp / calls) / (positives / n)) if calls and positives else 0.0
        rows.append({
            "decile": decile,
            "calls": calls,
            "conversions": cumulative_tp,
            "response_rate": float(cumulative_tp / calls) if calls else 0.0,
            "cumulative_capture": float(cumulative_tp / positives) if positives else 0.0,
            "lift": lift,
            "alift": lift,
            "net": float(net),
        })
    return rows


def build_artifact_curves(y, p, cost=DEFAULT_COST, profit=DEFAULT_PROFIT):
    fpr, tpr, roc_thresholds = roc_curve(y, p)
    keep = np.linspace(0, len(fpr) - 1, min(120, len(fpr))).astype(int)
    precision, recall, pr_thresholds = precision_recall_curve(y, p)
    keep_pr = np.linspace(0, len(pr_thresholds) - 1, min(120, len(pr_thresholds))).astype(int)
    return {
        "roc": {
            "fpr": [float(v) for v in fpr[keep]],
            "tpr": [float(v) for v in tpr[keep]],
            "threshold": [float(v) if np.isfinite(v) else 1.0 for v in roc_thresholds[keep]],
            "auc": float(roc_auc_score(y, p)),
        },
        "pr": {
            "precision": [float(v) for v in precision[keep_pr]],
            "recall": [float(v) for v in recall[keep_pr]],
            "threshold": [float(v) for v in pr_thresholds[keep_pr]],
            "average_precision": float(average_precision_score(y, p)),
        },
        "thresholds": threshold_curve(y, p, cost, profit),
        "gains": gains_curve(y, p, cost, profit),
    }


def outlier_distributions(frame: pd.DataFrame, spec) -> dict:
    """Export the descriptive before-and-after view used by the data page."""
    encoded = engineer(frame, spec.mode, spec.categorical_levels)
    bounds = fit_bounds(encoded, "winsor", spec.numeric_names)
    after = apply_bounds(encoded, bounds, spec.numeric_names)
    variables = {}
    for column in spec.numeric_names:
        before_values = encoded[column].to_numpy()
        after_values = after[column].to_numpy()
        low = float(min(before_values.min(), after_values.min()))
        high = float(max(before_values.max(), after_values.max()))
        edges = np.linspace(low, high, 25)
        before_counts, _ = np.histogram(before_values, bins=edges)
        after_counts, _ = np.histogram(after_values, bins=edges)
        variables[column] = {
            "before": {
                "mean": float(before_values.mean()), "std": float(before_values.std()),
                "min": float(before_values.min()), "max": float(before_values.max()),
                "p01": float(np.quantile(before_values, .01)), "p99": float(np.quantile(before_values, .99)),
            },
            "after": {
                "mean": float(after_values.mean()), "std": float(after_values.std()),
                "min": float(after_values.min()), "max": float(after_values.max()),
                "p01": float(np.quantile(after_values, .01)), "p99": float(np.quantile(after_values, .99)),
            },
            "changed_rows": int((np.abs(before_values - after_values) > 1e-12).sum()),
            "bins": [float(value) for value in edges],
            "before_counts": [int(value) for value in before_counts],
            "after_counts": [int(value) for value in after_counts],
        }
    return {"method": "winsor",
            "scope": "descriptive full-file winsorization; the model transform is fitted inside each training fold",
            "note": "Descriptive full-file view; the fitted bounds used by the models are recomputed inside each training fold.",
            "variables": variables}


def global_linear_shap(bundle: dict, frame: pd.DataFrame) -> tuple[list[dict], float]:
    spec = bundle["spec"]
    pipeline = bundle["pipeline"]
    encoded = matrix(frame, spec, bundle["bounds"])
    scaler = pipeline.named_steps["scale"]
    classifier = pipeline.named_steps["classifier"]
    z = scaler.transform(encoded)
    contributions = z * classifier.coef_[0]
    mean_abs = np.abs(contributions).mean(axis=0)
    rows = [{"feature": name, "mean_abs_shap": float(value)}
            for name, value in zip(spec.feature_names, mean_abs)]
    rows.sort(key=lambda row: -row["mean_abs_shap"])
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    logits = pipeline.decision_function(encoded)
    additivity = float(np.max(np.abs(classifier.intercept_[0] + contributions.sum(axis=1) - logits)))
    return rows, additivity


def fit_live(frame: pd.DataFrame, spec, method: str) -> dict:
    encoded = engineer(frame, spec.mode, spec.categorical_levels)
    bounds = fit_bounds(encoded, method, spec.numeric_names)
    x = apply_bounds(encoded, bounds, spec.numeric_names)
    if method == "iforest":
        x = x.loc[bounds["keep_mask"]]
    y = (frame[TARGET] == "yes").to_numpy(dtype=int)
    if method == "iforest":
        y = y[bounds["keep_mask"]]
    pipeline = make_logistic(1.0).fit(x, y)
    oof_raw = cross_val_predict(
        make_logistic(1.0), x, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        method="predict_proba", n_jobs=-1,
    )[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof_raw, y)
    return {"mode": spec.mode, "spec": spec, "bounds": bounds, "pipeline": pipeline, "calibrator": calibrator}


def live_shap_basis(bundle: dict) -> dict:
    classifier = bundle["pipeline"].named_steps["classifier"]
    return {
        "feature_names": bundle["spec"].feature_names,
        "coefficients": {name: float(value) for name, value in zip(bundle["spec"].feature_names, classifier.coef_[0])},
        "base_log_odds": float(classifier.intercept_[0]),
    }


def main() -> None:
    started = time.time()
    ARTIFACTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    log("loading raw campaign data")
    frame = load_raw()
    # Descriptive distributions use the full file; model bounds remain fold-local.
    y = (frame[TARGET] == "yes").to_numpy(dtype=int)
    if len(frame) != 45211 or int(y.sum()) != 5289:
        raise RuntimeError("unexpected dataset shape or target count")

    try:
        import torch
        if torch.cuda.is_available():
            GPU["proof"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        probe = XGBClassifier(n_estimators=8, max_depth=3, tree_method="hist", device="cuda",
                              n_jobs=1, verbosity=0, eval_metric="logloss")
        probe.fit(engineer(frame.iloc[:500], "post_call", category_levels(frame)), y[:500])
        GPU["device"] = "cuda"
    except Exception as exc:
        log(f"CUDA XGBoost unavailable, falling back to CPU: {exc}")
        GPU["device"] = "cpu"
    log(f"XGBoost device: {GPU['device']}")

    specs = {mode: build_spec(frame, mode) for mode in MODES}
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(frame, y))

    outliers = {}
    for mode in MODES:
        log(f"outlier comparison inside training folds, {mode}")
        outliers[mode] = outlier_comparison(frame, specs[mode], folds)
        log(f"outlier handling fixed at: {outliers[mode]['chosen']}")

    all_models: dict[str, Any] = {}
    oof: dict[str, np.ndarray] = {}
    fold_id = np.zeros(len(frame), dtype=np.int16)
    for fold, (_, test_index) in enumerate(folds):
        fold_id[test_index] = fold

    for mode in MODES:
        spec = specs[mode]
        method = OUTLIER_METHOD
        all_models[mode] = {}
        for name in MODEL_ORDER:
            log(f"benchmark {mode}, {name}")
            records = []
            raw_oof = np.full(len(frame), np.nan, dtype=float)
            iso_oof = np.full(len(frame), np.nan, dtype=float)
            platt_oof = None
            if name == "logistic":
                platt_oof = np.full(len(frame), np.nan, dtype=float)
            for fold, (train_index, test_index) in enumerate(folds):
                x_train, y_train, x_test, y_test, info = prepare_fold(
                    frame, train_index, test_index, spec, method
                )
                model = tune_model(name, x_train, y_train)
                raw_p = model.predict_proba(x_test)[:, 1]
                iso_p = fit_calibrated(model, x_train, y_train, x_test, "isotonic")
                row = {
                    "fold": fold + 1,
                    "metrics": metrics(y_test, iso_p),
                    "raw_metrics": metrics(y_test, raw_p),
                    "n_train": info["n_train"],
                    "n_test": info["n_test"],
                    "capped_rows": info["capped_rows"],
                    "removed_rows": info["removed_rows"],
                }
                if name == "logistic":
                    platt_p = fit_calibrated(model, x_train, y_train, x_test, "sigmoid")
                    row["platt_metrics"] = metrics(y_test, platt_p)
                    platt_oof[test_index] = platt_p
                records.append(row)
                raw_oof[test_index] = raw_p
                iso_oof[test_index] = iso_p
            summary = summarize(records, "metrics")
            raw_summary = summarize(records, "raw_metrics")
            model_block = {
                "label": MODEL_LABELS[name],
                "calibration": "isotonic",
                "summary": summary,
                "raw_summary": raw_summary,
                "folds": records,
            }
            if name == "logistic":
                model_block["platt_summary"] = summarize(records, "platt_metrics")
                oof[f"{mode}__logistic__platt"] = platt_oof
            all_models[mode][name] = model_block
            oof[f"{mode}__{name}__raw"] = raw_oof
            oof[f"{mode}__{name}__isotonic"] = iso_oof
            log(f"{mode} {name}: PR-AUC {summary['pr_auc']['mean']:.4f}, "
                f"ROC-AUC {summary['roc_auc']['mean']:.4f}, Brier {summary['brier']['mean']:.4f}")

    duration_frame = engineer(frame, "post_call", category_levels(frame))
    duration_oof = np.full(len(frame), np.nan)
    for train_index, test_index in folds:
        model = make_logistic(1.0).fit(duration_frame[["duration"]].iloc[train_index],
                                       y[train_index])
        duration_oof[test_index] = model.predict_proba(duration_frame[["duration"]].iloc[test_index])[:, 1]
    duration_metrics = metrics(y, duration_oof)

    leakage = {}
    for mode in MODES:
        best = max(MODEL_ORDER, key=lambda name: all_models[mode][name]["summary"]["pr_auc"]["mean"])
        leakage[mode] = {
            "best_model": best,
            "metrics": all_models[mode][best]["summary"],
        }
    leakage["delta_best_roc_auc"] = (leakage["post_call"]["metrics"]["roc_auc"]["mean"] -
                                     leakage["pre_call"]["metrics"]["roc_auc"]["mean"])
    leakage["delta_best_pr_auc"] = (leakage["post_call"]["metrics"]["pr_auc"]["mean"] -
                                    leakage["pre_call"]["metrics"]["pr_auc"]["mean"])
    leakage["logistic"] = {
        mode: all_models[mode]["logistic"]["summary"] for mode in MODES
    }
    leakage["paired"] = {
        "model": "logistic",
        "label": "Regularized logistic, identical pipeline",
        "pre_call": all_models["pre_call"]["logistic"]["summary"],
        "post_call": all_models["post_call"]["logistic"]["summary"],
        "delta_roc_auc": (all_models["post_call"]["logistic"]["summary"]["roc_auc"]["mean"] -
                          all_models["pre_call"]["logistic"]["summary"]["roc_auc"]["mean"]),
        "delta_pr_auc": (all_models["post_call"]["logistic"]["summary"]["pr_auc"]["mean"] -
                         all_models["pre_call"]["logistic"]["summary"]["pr_auc"]["mean"]),
        "note": "Same model family, same features except duration, same folds and calibration.",
    }
    leakage["duration_only"] = duration_metrics
    leakage["note"] = ("The paired logistic delta isolates duration because only the duration column changes. "
                       "The best-model rows are separate leaderboard entries, not the leakage estimate. "
                       "The delta is descriptive of the saved campaign data, not a causal effect.")

    curves = {}
    calibration = {}
    shap = {}
    business = {}
    local_examples = {}
    for mode in MODES:
        spec = specs[mode]
        logistic_iso = oof[f"{mode}__logistic__isotonic"].astype(float)
        logistic_raw = oof[f"{mode}__logistic__raw"].astype(float)
        logistic_platt = oof[f"{mode}__logistic__platt"].astype(float)
        calibration[mode] = {
            "raw": reliability(y, logistic_raw),
            "platt": reliability(y, logistic_platt),
            "isotonic": reliability(y, logistic_iso),
        }
        best = max(MODEL_ORDER, key=lambda name: all_models[mode][name]["summary"]["pr_auc"]["mean"])
        best_p = oof[f"{mode}__{best}__isotonic"].astype(float)
        curves[mode] = {"best_model": best, "best_label": MODEL_LABELS[best],
                        **build_artifact_curves(y, best_p)}
        curves[mode]["confusion"] = []
        for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            cm = confusion_matrix(y, (best_p >= threshold).astype(int), labels=[0, 1])
            curves[mode]["confusion"].append({
                "threshold": threshold,
                "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
            })
        business[mode] = {
            "default_cost": DEFAULT_COST,
            "default_profit": DEFAULT_PROFIT,
            "thresholds": threshold_curve(y, logistic_iso, DEFAULT_COST, DEFAULT_PROFIT),
            "deciles": gains_curve(y, logistic_iso, DEFAULT_COST, DEFAULT_PROFIT),
        }
        business[mode]["optimal_decile"] = int(max(
            business[mode]["deciles"], key=lambda row: row["net"]
        )["decile"])
        business[mode]["optimal_threshold"] = float(max(
            business[mode]["thresholds"], key=lambda row: row["net"]
        )["threshold"])

    live_bundles = {}
    shap_additivity = {}
    for mode in MODES:
        log(f"fitting live bundle, {mode}")
        bundle = fit_live(frame, specs[mode], OUTLIER_METHOD)
        path = MODELS / f"live_{mode}.joblib"
        joblib.dump(bundle, path, compress=3)
        live_bundles[mode] = bundle
        shap[mode], additivity = global_linear_shap(bundle, frame)
        shap_additivity[mode] = additivity
        log(f"live {mode} saved ({path.stat().st_size:,} bytes), SHAP additivity {additivity:.2e}")
        sample = frame.sample(min(8, len(frame)), random_state=RANDOM_STATE)
        local_examples[mode] = []
        for _, row in sample.iterrows():
            prediction = predict_bundle(bundle, row.to_frame().T)
            top = sorted(
                [{"feature": feature, "contribution": float(value)}
                 for feature, value in zip(prediction["feature_names"], prediction["contributions"])],
                key=lambda item: -abs(item["contribution"]),
            )[:8]
            local_examples[mode].append({
                "probability": prediction["probability"],
                "raw_probability": prediction["raw_probability"],
                "top": top,
            })
    schema = {
        "target": TARGET,
        "positive_label": POSITIVE_LABEL,
        "class_names": CLASS_NAMES,
        "raw_features": RAW_FEATURES,
        "raw_numeric": RAW_NUMERIC,
        "raw_categorical": RAW_CATEGORICAL,
        "modes": {mode: specs[mode].as_dict() for mode in MODES},
        "live_models": {mode: f"models/live_{mode}.joblib" for mode in MODES},
        "category_baselines": {
            column: specs["post_call"].categorical_levels[column][0]
            for column in RAW_CATEGORICAL
        },
        "feature_engineering": {
            "method": "one-hot encoding with drop_first=True",
            "original_columns_preserved": True,
            "duration_removed_in_pre_call": True,
            "outlier_order": "after feature engineering, fitted inside each outer training fold",
        },
    }
    write_json(MODELS / "feature_schema.json", schema)
    write_json(MODELS / "local_shap_basis.json", {
        mode: live_shap_basis(live_bundles[mode]) for mode in MODES
    })
    np.savez_compressed(
        ARTIFACTS / "oof_predictions.npz",
        y=y.astype(np.int8),
        fold=fold_id.astype(np.int8),
        **oof,
    )

    artifact = {
        "schema_version": "2.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": "data/Bank_Portugal.csv",
            "sha256": sha256(DATA),
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "target": TARGET,
            "positive_rate": float(y.mean()),
            "missing_values": int(frame.isna().sum().sum()),
            "duration_note": "duration is only observed after the call ends",
        },
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "catboost": catboost.__version__,
            "optuna": optuna.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "gpu": GPU["proof"],
            "xgboost_device": GPU["device"],
            "cuda_available": GPU["device"] == "cuda",
        },
        "protocol": {
            "outer": "StratifiedKFold",
            "outer_splits": N_SPLITS,
            "inner": "StratifiedKFold",
            "inner_splits": INNER_SPLITS,
            "random_state": RANDOM_STATE,
            "selection_metric": "mean outer-fold PR-AUC for the reported leaderboard",
            "calibration": "isotonic, fitted inside the outer training fold",
            "positive_class": "term deposit subscribed",
            "outlier_method": OUTLIER_METHOD,
            "outlier_selection": "fixed before test scoring",
            "outlier_scope": "methods compared by inner training CV inside each outer training fold; outer test rows are never used to choose handling",
            "leakage_comparison": "paired regularized logistic, identical folds and features except duration",
            "note": ("Features are deterministic one-hot columns. Outlier bounds, scaling, tuning and "
                     "calibration are fitted on the outer training fold only. The test fold is scored once."),
        },
        "feature_engineering": {
            "raw_columns": RAW_FEATURES,
            "categorical": RAW_CATEGORICAL,
            "numeric": RAW_NUMERIC,
            "method": "one-hot, drop_first=True",
            "pre_call_features": specs["pre_call"].feature_names,
            "post_call_features": specs["post_call"].feature_names,
            "dropped_baselines": schema["category_baselines"],
            "duration_excluded_pre_call": True,
            "original_encoded_columns": len(specs["post_call"].feature_names),
        },
        "outliers": {
            mode: {key: value for key, value in outliers[mode].items() if key != "chosen"}
            | {"chosen": outliers[mode]["chosen"]}
            for mode in MODES
        },
        "outlier_distributions": {
            mode: outlier_distributions(frame, specs[mode]) for mode in MODES
        },
        "models": all_models,
        "leaderboard": {
            mode: sorted(
                [
                    {
                        "model": name,
                        "label": MODEL_LABELS[name],
                        "calibration": "isotonic",
                        **{metric: all_models[mode][name]["summary"][metric]["mean"]
                           for metric in ["roc_auc", "pr_auc", "brier", "ece", "f1"]},
                    }
                    for name in MODEL_ORDER
                ],
                key=lambda row: (-row["pr_auc"], row["brier"]),
            )
            for mode in MODES
        },
        "leakage": leakage,
        "curves": curves,
        "calibration": calibration,
        "business": business,
        "shap": {
            mode: {
                "global": shap[mode],
                "local_examples": local_examples[mode],
                "space": "log-odds contribution of the live standardized logistic model",
                "additivity_max_abs": shap_additivity[mode],
                "note": ("The live calculator computes the same closed-form linear SHAP values for "
                         "any input row; the saved samples are audit examples, not a lookup table."),
            }
            for mode in MODES
        },
        "deployment": {
            "live_model": "regularized logistic regression",
            "why_logistic": ("The calculator needs exact per-client explanations with no SHAP runtime on "
                             "Heroku. Linear SHAP is exact for this model and cheap at request time."),
            "files": {mode: f"models/live_{mode}.joblib" for mode in MODES},
            "schema": "models/feature_schema.json",
            "shap_basis": "models/local_shap_basis.json",
            "model_sha256": {mode: sha256(MODELS / f"live_{mode}.joblib") for mode in MODES},
            "note": "XGBoost, LightGBM, CatBoost, Optuna and SHAP are offline training dependencies only.",
        },
        "runtime_seconds": float(time.time() - started),
    }
    write_json(ARTIFACTS / "bank_benchmarks.json", artifact)
    log(f"wrote artifact in {artifact['runtime_seconds']:.1f}s")
    print(json.dumps({"leakage": leakage["delta_best_roc_auc"],
                      "leaderboard": artifact["leaderboard"]}, indent=2))


if __name__ == "__main__":
    main()
