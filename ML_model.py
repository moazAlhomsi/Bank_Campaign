"""Benchmark panels, leakage audit and the live campaign calculator."""
from __future__ import annotations

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, roc_auc_score, roc_curve

import ui
from bank_features import (MODE_LABELS, RAW_CATEGORICAL, RAW_NUMERIC, ROOT, predict_bundle,
                           raw_row)

MODE_ORDER = ["pre_call", "post_call"]
MODE_HELP = {
    "pre_call": "Before dialing. Duration is unavailable.",
    "post_call": "After the call. Duration is known and is a leakage benchmark, not a targeting model.",
}
LABELS = {
    "age": "Age",
    "balance": "Balance",
    "day": "Day of month",
    "duration": "Call duration",
    "campaign": "Contacts this campaign",
    "pdays": "Days since previous contact",
    "previous": "Previous contacts",
}
MODEL_LABELS = {
    "logistic": "Regularized logistic",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}


@st.cache_resource(show_spinner=False)
def load_bundle(path: str):
    return joblib.load(path)


def _mode_selector(key: str) -> str:
    mode = st.radio(
        "Model view",
        MODE_ORDER,
        format_func=lambda value: MODE_LABELS[value],
        horizontal=True,
        key=key,
    )
    st.caption(MODE_HELP[mode])
    return mode


def _table(rows: list[dict], percent: tuple[str, ...] = (), digits: int = 3) -> None:
    frame = pd.DataFrame(rows)
    config = {}
    for column in frame.columns:
        if column in percent:
            config[column] = st.column_config.NumberColumn(format="%.1f%%")
        elif frame[column].dtype.kind in "if":
            config[column] = st.column_config.NumberColumn(format=f"%.{digits}f")
    st.dataframe(frame, hide_index=True, width="stretch", column_config=config)


def run_ML_model(artifact: dict) -> None:
    ui.section(
        "01",
        "The leakage audit",
        "Two views share one split. The pre-call model omits duration; the post-call model includes it. "
        "The second number is a benchmark for how much a post-dial field can inflate ranking, not a deployable score.",
    )
    mode = _mode_selector("benchmark_mode")
    leakage = artifact["leakage"]
    paired = leakage["paired"]
    pre = paired["pre_call"]
    post = paired["post_call"]
    duration = leakage["duration_only"]
    ui.metrics([
        ("Pre-call ROC-AUC", ui.fmt(pre["roc_auc"]["mean"]), "Paired logistic, duration excluded", "cyan"),
        ("Post-call ROC-AUC", ui.fmt(post["roc_auc"]["mean"]), "Paired logistic, duration included", "emerald"),
        ("Duration gap", f"+{paired['delta_roc_auc']:.3f}", "Same model, one added field", "amber"),
        ("Duration-only AUC", ui.fmt(duration["roc_auc"]), "One field, no client attributes", ""),
    ])

    comparison = []
    for name in ["pre_call", "post_call"]:
        row = paired[name]
        comparison.append({
            "View": MODE_LABELS[name],
            "Model": paired["label"],
            "PR-AUC": row["pr_auc"]["mean"],
            "ROC-AUC": row["roc_auc"]["mean"],
            "Brier": row["brier"]["mean"],
            "ECE": row["ece"]["mean"],
        })
    comparison.append({
        "View": "Duration only",
        "Model": "Logistic on duration",
        "PR-AUC": duration["pr_auc"],
        "ROC-AUC": duration["roc_auc"],
        "Brier": duration["brier"],
        "ECE": duration["ece"],
    })
    _table(comparison)
    st.markdown(
        '<p class="caption">The two paired rows use the same model family, folds and features except duration. '
        'The leaderboard below carries the best model for each view; those are different families and are not the leakage estimate. '
        'The duration-only row isolates the field.</p>',
        unsafe_allow_html=True,
    )

    ui.section(
        "02",
        "Model comparison",
        "Five models, one stratified outer loop. Each outer fold tunes on its own training rows, fits isotonic calibration "
        "on those rows and scores the untouched test rows once. The table orders by mean PR-AUC.",
    )
    rows = []
    for row in artifact["leaderboard"][mode]:
        rows.append({
            "Model": row["label"],
            "PR-AUC": row["pr_auc"],
            "ROC-AUC": row["roc_auc"],
            "Brier": row["brier"],
            "ECE": row["ece"],
            "F1 at 0.50": row["f1"],
        })
    _table(rows)
    st.markdown(
        f'<p class="caption">Positive class: term deposit subscribed. The deployed calculator uses a regularized logistic model, '
        f'not the table leader, because its per-client contributions can be computed exactly without a SHAP runtime. '
        f'Outlier method: <strong>{artifact["outliers"][mode]["chosen"]}</strong>, fixed before scoring; '
        f'the alternatives are compared only by inner training CV.</p>',
        unsafe_allow_html=True,
    )

    ui.section(
        "03",
        "Ranking and calibration",
        "ROC and PR curves are computed from out-of-fold predictions. The calibration panel compares the live logistic "
        "surface before calibration, with Platt scaling and with isotonic regression.",
    )
    curve = artifact["curves"][mode]
    roc_frame = pd.DataFrame(curve["roc"])
    pr_frame = pd.DataFrame(curve["pr"])
    tab_roc, tab_pr = st.tabs(["ROC", "Precision and recall"])
    with tab_roc:
        roc = (
            alt.Chart(roc_frame)
            .mark_line(color=ui.CYAN, strokeWidth=1.8)
            .encode(x=alt.X("fpr:Q", title="False positive rate"),
                    y=alt.Y("tpr:Q", title="True positive rate"))
            .properties(title=f"{curve['best_label']}, ROC-AUC {curve['roc']['auc']:.3f}")
        )
        diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color=ui.MUTED, strokeDash=[5, 5], strokeWidth=1
        ).encode(x="x:Q", y="y:Q")
        st.altair_chart(ui.chart_style((roc + diagonal), 340), width="stretch")
    with tab_pr:
        pr = (
            alt.Chart(pr_frame)
            .mark_line(color=ui.EMERALD, strokeWidth=1.8)
            .encode(x=alt.X("recall:Q", title="Recall"),
                    y=alt.Y("precision:Q", title="Precision"))
            .properties(title=f"{curve['best_label']}, PR-AUC {curve['pr']['average_precision']:.3f}")
        )
        st.altair_chart(ui.chart_style(pr, 340), width="stretch")

    calibration_rows = []
    for method, bins in artifact["calibration"][mode].items():
        for row in bins:
            if row["count"]:
                calibration_rows.append({
                    "method": {"raw": "Uncalibrated", "platt": "Platt", "isotonic": "Isotonic"}[method],
                    "mean_probability": row["mean_probability"],
                    "observed_rate": row["observed_rate"],
                    "count": row["count"],
                })
    calibration = pd.DataFrame(calibration_rows)
    base = (
        alt.Chart(calibration)
        .mark_line(point=alt.OverlayMarkDef(size=28, filled=True), strokeWidth=1.8)
        .encode(
            x=alt.X("mean_probability:Q", title="Mean predicted probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed_rate:Q", title="Observed subscription rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("method:N", title=None, scale=alt.Scale(range=[ui.MUTED, ui.CYAN, ui.EMERALD])),
            tooltip=["method:N", "count:Q", alt.Tooltip("mean_probability:Q", format=".3f"),
                     alt.Tooltip("observed_rate:Q", format=".3f")],
        )
    )
    perfect = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        color=ui.MUTED, strokeDash=[4, 4], strokeWidth=1
    ).encode(x="x:Q", y="y:Q")
    st.altair_chart(ui.chart_style(base + perfect, 340), width="stretch")
    st.markdown(
        '<p class="caption">Brier loss and expected calibration error are reported in the model table. A curve close to the diagonal is better calibrated, '
        'not necessarily better ranked.</p>',
        unsafe_allow_html=True,
    )

    ui.section(
        "04",
        "Cumulative gains and ALIFT",
        "Contacts are sorted by the live logistic score, then grouped into deciles. The table shows what the campaign captures "
        "if it calls a prefix of the ranked list. ALIFT is accumulated lift: response rate divided by the campaign base rate.",
    )
    gains = pd.DataFrame(curve["gains"])
    gains["capture_pct"] = gains["cumulative_capture"] * 100
    gains["response_pct"] = gains["response_rate"] * 100
    chart = (
        alt.Chart(gains)
        .mark_line(point=True, color=ui.EMERALD, strokeWidth=1.8)
        .encode(
            x=alt.X("decile:O", title="Target decile, best first"),
            y=alt.Y("capture_pct:Q", title="Percent of all subscribers captured"),
            tooltip=["decile:O", "calls:Q", "conversions:Q", "response_pct:Q", "alift:Q"],
        )
    )
    st.altair_chart(ui.chart_style(chart, 310), width="stretch")
    _table([
        {"Decile": int(row["decile"]), "Calls": int(row["calls"]), "Subscribers": int(row["conversions"]),
         "Response": row["response_pct"], "ALIFT": row["alift"]}
        for row in gains.to_dict("records")
    ], percent=("Response",), digits=2)

    ui.section(
        "05",
        "Confusion matrix at a threshold",
        "The threshold is a campaign decision. Moving it changes the number of calls and the mix of missed subscribers and wasted calls.",
    )
    threshold = st.slider("Threshold", 0.10, 0.90, 0.50, 0.05, key=f"benchmark_threshold_{mode}")
    confusion_rows = curve["confusion"]
    point = min(confusion_rows, key=lambda row: abs(row["threshold"] - threshold))
    matrix = pd.DataFrame(
        [[point["tn"], point["fp"]], [point["fn"], point["tp"]]],
        index=["Actual no", "Actual yes"],
        columns=["Predicted no", "Predicted yes"],
    )
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.dataframe(matrix, width="stretch")
    with right:
        precision = point["tp"] / (point["tp"] + point["fp"]) if point["tp"] + point["fp"] else 0.0
        recall = point["tp"] / (point["tp"] + point["fn"]) if point["tp"] + point["fn"] else 0.0
        st.markdown(
            f'<p class="body-copy">At threshold <strong>{point["threshold"]:.2f}</strong>, the model selects '
            f'<strong>{point["tp"] + point["fp"]:,}</strong> contacts, catches <strong>{point["tp"]:,}</strong> subscribers, '
            f'and misses <strong>{point["fn"]:,}</strong>. Precision is <strong>{precision:.1%}</strong>; recall is '
            f'<strong>{recall:.1%}</strong>.</p>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<p class="caption">The matrix is computed from out-of-fold predictions for the table-leading model. '
        'The calculator below uses the live logistic model and its own threshold.</p>',
        unsafe_allow_html=True,
    )

    ui.section(
        "06",
        "What the model reads",
        "Linear SHAP values for the live logistic model. A positive value raises the log-odds of a term deposit; "
        "a negative value lowers them. The values add to the raw log-odds before calibration.",
    )
    shap_rows = pd.DataFrame(artifact["shap"][mode]["global"]).head(12)
    shap_rows["label"] = shap_rows["feature"].map(_feature_label)
    chart = (
        alt.Chart(shap_rows)
        .mark_bar(size=14, color=ui.CYAN)
        .encode(
            x=alt.X("mean_abs_shap:Q", title="Mean absolute log-odds contribution"),
            y=alt.Y("label:N", title=None, sort="-x"),
            tooltip=["label:N", alt.Tooltip("mean_abs_shap:Q", format=".4f")],
        )
    )
    st.altair_chart(ui.chart_style(chart, 330), width="stretch")
    st.markdown(
        f'<p class="caption">Additivity check: {artifact["shap"][mode]["additivity_max_abs"]:.2e} maximum absolute error. '
        'This is a linear model, so the attribution is exact rather than an approximation.</p>',
        unsafe_allow_html=True,
    )

    with st.expander("Original models on the original saved split"):
        _legacy_models()


def _feature_label(feature: str) -> str:
    if feature in LABELS:
        return LABELS[feature]
    if "_" in feature:
        base, value = feature.split("_", 1)
        return f"{base.replace('_', ' ').title()}: {value}"
    return feature.replace("_", " ").title()


def _legacy_models() -> None:
    st.markdown(
        '<p class="body-copy">The first version of this project trained a logistic regression and a small multilayer '
        'perceptron on a fixed 80/20 split. Those pickles and the original test matrix are still in the repository. '
        'The metrics below load them unchanged.</p>',
        unsafe_allow_html=True,
    )
    try:
        x_train = pd.read_csv(ROOT / "data" / "x_train.csv").iloc[:, 1:]
        y_train = pd.read_csv(ROOT / "data" / "y_train.csv").iloc[:, 1].to_numpy().ravel()
        x_test = pd.read_csv(ROOT / "data" / "x_test.csv").iloc[:, 1:]
        y_test = pd.read_csv(ROOT / "data" / "y_test.csv").iloc[:, 1].to_numpy().ravel()
        rows = []
        report_rows = []
        roc_rows = []
        for name, path in [("Logistic regression", ROOT / "model" / "LogisticRegression.pkl"),
                           ("Multilayer perceptron", ROOT / "model" / "MLPClassifier.pkl")]:
            model = joblib.load(path)
            probability = model.predict_proba(x_test)[:, 1]
            train_probability = model.predict_proba(x_train)[:, 1]
            prediction = (probability >= 0.5).astype(int)
            train_prediction = (train_probability >= 0.5).astype(int)
            fpr, tpr, _ = roc_curve(y_test, probability)
            roc_rows.extend({"Model": name, "False positive rate": float(x),
                             "True positive rate": float(y)} for x, y in zip(fpr, tpr))
            test_report = classification_report(y_test, prediction, output_dict=True, zero_division=0)
            rows.append({
                "Model": name,
                "Train ROC-AUC": float(roc_auc_score(y_train, train_probability)),
                "Test ROC-AUC": float(roc_auc_score(y_test, probability)),
                "Test accuracy": float((prediction == y_test).mean()),
                "Positive precision": float(test_report["1"]["precision"]),
                "Positive recall": float(test_report["1"]["recall"]),
                "Positive F1": float(test_report["1"]["f1-score"]),
                "Test rows": len(y_test),
            })
            for split, truth, predicted in [("Train", y_train, train_prediction), ("Test", y_test, prediction)]:
                report = classification_report(truth, predicted, output_dict=True, zero_division=0)
                for label in ["0", "1", "macro avg"]:
                    report_rows.append({
                        "Model": name, "Split": split, "Class": label,
                        "Precision": float(report[label]["precision"]),
                        "Recall": float(report[label]["recall"]),
                        "F1": float(report[label]["f1-score"]),
                        "Support": int(report[label]["support"]),
                    })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        roc_frame = pd.DataFrame(roc_rows)
        roc_chart = (
            alt.Chart(roc_frame)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("False positive rate:Q", title="False positive rate"),
                y=alt.Y("True positive rate:Q", title="True positive rate"),
                color=alt.Color("Model:N", scale=alt.Scale(range=[ui.CYAN, ui.EMERALD])),
                tooltip=["Model:N", alt.Tooltip("False positive rate:Q", format=".3f"),
                         alt.Tooltip("True positive rate:Q", format=".3f")],
            )
            .properties(title="Original saved models, ROC")
        )
        st.altair_chart(ui.chart_style(roc_chart, 300), width="stretch")
        st.markdown("#### Original classification report at threshold 0.50")
        st.dataframe(pd.DataFrame(report_rows), hide_index=True, width="stretch")
        st.caption("These are the saved baseline models, not the new nested-CV benchmark. They include duration and use the original split.")
    except Exception as error:
        st.caption(f"The saved baseline could not be loaded in this environment: {error}")


def run_calculator(artifact: dict, schema: dict) -> None:
    ui.section(
        "01",
        "Campaign economics",
        "Set the cost of a call and the profit from a completed term deposit. The campaign curve is computed from out-of-fold "
        "predictions of the live logistic model. The calculator does not pretend that a call is free.",
    )
    mode = _mode_selector("calculator_mode")
    cost, profit = st.columns(2)
    with cost:
        call_cost = st.number_input("Cost per call", min_value=0.5, max_value=50.0, value=5.0, step=0.5,
                                    help="Fully loaded cost of one outbound contact.")
    with profit:
        deposit_profit = st.number_input("Profit per term deposit", min_value=10.0, max_value=1000.0, value=100.0,
                                         step=10.0, help="Illustrative margin, not a bank P&L figure.")
    threshold = st.slider("Decision threshold for a call", 0.01, 0.99, 0.50, 0.01,
                          key=f"calculator_threshold_{mode}")
    curve = pd.DataFrame(artifact["business"][mode]["thresholds"])
    curve["net"] = curve["tp"] * deposit_profit - curve["calls"] * call_cost
    selected = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
    deciles = pd.DataFrame(artifact["business"][mode]["deciles"])
    deciles["net"] = deciles["conversions"] * deposit_profit - deciles["calls"] * call_cost
    best_decile = deciles.loc[deciles["net"].idxmax()]
    best_threshold = curve.loc[curve["net"].idxmax()]
    spend = float(selected["calls"]) * call_cost
    roi = float(selected["net"]) / spend if spend else 0.0
    ui.metrics([
        ("Expected net profit", f"${selected['net']:,.0f}", f"{int(selected['calls']):,} calls, {int(selected['tp']):,} deposits", "emerald"),
        ("Return on call spend", f"{roi:.1%}", f"${selected['net']:,.0f} net on ${spend:,.0f} spend", "cyan"),
        ("Optimal target decile", f"Decile {int(best_decile['decile'])}", f"${best_decile['net']:,.0f} net, {int(best_decile['conversions']):,} deposits", "amber"),
        ("Best threshold in curve", f"{best_threshold['threshold']:.2f}", f"${best_threshold['net']:,.0f} campaign net", ""),
    ])
    net_frame = curve[["threshold", "net"]].copy()
    net_chart = (
        alt.Chart(net_frame)
        .mark_area(color=ui.CYAN, opacity=0.12)
        .encode(x=alt.X("threshold:Q", title="Decision threshold"), y=alt.Y("net:Q", title="Campaign net"))
    )
    line = (
        alt.Chart(net_frame)
        .mark_line(color=ui.CYAN, strokeWidth=1.8)
        .encode(x="threshold:Q", y="net:Q")
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color=ui.EMERALD, strokeDash=[4, 4])
        .encode(x="threshold:Q")
    )
    st.altair_chart(ui.chart_style(net_chart + line + rule, 300), width="stretch")
    st.markdown(
        f'<p class="caption">At threshold {threshold:.2f} the replay uses <strong>{int(selected["calls"]):,}</strong> calls and '
        f'<strong>{int(selected["tp"]):,}</strong> deposits against a {artifact["dataset"]["positive_rate"]:.1%} base rate. '
        'Net profit is deposits times margin minus calls times cost; return is net divided by call spend. '
        'The curve is a descriptive replay of out-of-fold contacts; it is not a guarantee of future response.</p>',
        unsafe_allow_html=True,
    )

    ui.section(
        "02",
        "One client",
        "Change the client and read the calibrated probability, the expected value of a call and the exact linear "
        "contributions behind the score. The pre-call view hides duration because it is unknown at dial time.",
    )
    values = _client_controls(schema, mode)
    bundle = load_bundle(ROOT / schema["live_models"][mode])
    prediction = predict_bundle(bundle, raw_row(**values))
    probability = prediction["probability"]
    expected = probability * deposit_profit - call_cost
    accepted = bool(probability >= threshold)
    left, middle = st.columns([1, 1], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="panel">
              <div class="probability-label">Calibrated probability of a term deposit</div>
              <div class="probability">{probability:.3f}</div>
              <div class="band">Raw logistic probability {prediction["raw_probability"]:.3f}. The difference is the isotonic calibration layer.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="caption">Expected value of this call: <strong>${expected:,.2f}</strong>. '
            f'Cost ${call_cost:,.2f}; expected deposit value ${probability * deposit_profit:,.2f}.</p>',
            unsafe_allow_html=True,
        )
    with middle:
        ui.verdict(accepted, probability, threshold,
                   f"The calibrated score is {probability - threshold:+.3f} relative to the threshold. "
                   f"The call is worth ${expected:,.2f} in expectation.")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.markdown('<p class="panel-title">Local linear SHAP drivers</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="body-copy">Each bar is the change in log-odds from the model baseline. Positive values raise the chance '
        'of a deposit; negative values lower it. The bars add to the raw log-odds; calibration is applied after.</p>',
        unsafe_allow_html=True,
    )
    contributions = pd.DataFrame({
        "feature": prediction["feature_names"],
        "contribution": prediction["contributions"],
    })
    contributions["label"] = contributions["feature"].map(_feature_label)
    contributions["magnitude"] = contributions["contribution"].abs()
    contributions = contributions.sort_values("magnitude", ascending=False).head(10)
    chart = (
        alt.Chart(contributions)
        .mark_bar(size=16)
        .encode(
            x=alt.X("contribution:Q", title="Log-odds contribution"),
            y=alt.Y("label:N", title=None, sort="-x"),
            color=alt.condition(alt.datum.contribution >= 0, alt.value(ui.EMERALD), alt.value(ui.AMBER)),
            tooltip=["label:N", alt.Tooltip("contribution:Q", format=".4f")],
        )
    )
    st.altair_chart(ui.chart_style(chart, 340), width="stretch")
    st.markdown(
        f'<p class="caption">Baseline log-odds {prediction["base_log_odds"]:.3f}; reconstructed log-odds {prediction["log_odds"]:.3f}. '
        'The live model is a regularized logistic regression, so these are exact Shapley values for a linear model.</p>',
        unsafe_allow_html=True,
    )
    with st.expander("How this client maps to the encoded matrix"):
        st.markdown(
            '<p class="body-copy">Categorical fields use the original drop-first encoding. The first category in each list is the reference level. '
            'Outlier bounds and the scaler were fitted before this request; no client-specific fitting occurs in the app.</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame({"Feature": prediction["feature_names"],
                                   "Encoded": prediction["encoded"]}).head(16),
                     hide_index=True, width="stretch")


def _client_controls(schema: dict, mode: str) -> dict:
    levels = schema["modes"][mode]["categorical_levels"]
    left, middle, right = st.columns(3, gap="large")
    with left:
        age = st.slider("Age", 18, 95, 40, key=f"age_{mode}")
        job = st.selectbox("Job", levels["job"], key=f"job_{mode}")
        marital = st.selectbox("Marital status", levels["marital"], key=f"marital_{mode}")
        education = st.selectbox("Education", levels["education"], key=f"education_{mode}")
        default = st.selectbox("Credit default", levels["default"], key=f"default_{mode}")
    with middle:
        balance = st.number_input("Average yearly balance", -8019, 102127, 1200, step=100, key=f"balance_{mode}")
        housing = st.selectbox("Housing loan", levels["housing"], key=f"housing_{mode}")
        loan = st.selectbox("Personal loan", levels["loan"], key=f"loan_{mode}")
        contact = st.selectbox("Contact channel", levels["contact"], key=f"contact_{mode}")
        day = st.slider("Day of month", 1, 31, 15, key=f"day_{mode}")
    with right:
        month = st.selectbox("Month", levels["month"], key=f"month_{mode}")
        campaign = st.number_input("Contacts this campaign", 1, 63, 1, step=1, key=f"campaign_{mode}")
        pdays = st.number_input("Days since previous contact", -1, 871, -1, step=1, key=f"pdays_{mode}")
        previous = st.number_input("Previous contacts", 0, 58, 0, step=1, key=f"previous_{mode}")
        poutcome = st.selectbox("Previous outcome", levels["poutcome"], key=f"poutcome_{mode}")
    duration = None
    if mode == "post_call":
        duration = st.slider("Call duration, seconds", 0, 4918, 180, key="duration_post_call")
    return {
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "balance": balance, "housing": housing, "loan": loan,
        "contact": contact, "day": day, "month": month, "campaign": campaign,
        "pdays": pdays, "previous": previous, "poutcome": poutcome, "duration": duration,
    }
