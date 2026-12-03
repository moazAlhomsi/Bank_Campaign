"""Bank term-deposit campaign: leakage-aware analytics and a live ROI calculator."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from EDA_model import run_EDA_model
from ML_model import run_ML_model, run_calculator
from ui import footer, hero, inject_theme, masthead, metrics, panel, section

ROOT = Path(__file__).resolve().parent
SOURCE = "https:" + "/" * 2 + "archive.ics.uci.edu/dataset/222/bank+marketing"

st.set_page_config(page_title="Bank campaign, measured", page_icon="◈", layout="wide")
inject_theme()


@st.cache_data(show_spinner=False)
def load_artifact() -> tuple[dict, dict]:
    artifact = json.loads((ROOT / "artifacts" / "bank_benchmarks.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "models" / "feature_schema.json").read_text(encoding="utf-8"))
    return artifact, schema


try:
    ARTIFACT, SCHEMA = load_artifact()
except FileNotFoundError:
    st.error("The research artifact is missing. Run scripts/train_local_artifacts.py first.")
    st.stop()

masthead(ARTIFACT)

with st.sidebar:
    st.markdown("### Bank campaign")
    st.caption("45,211 contacts. A term deposit is the positive class.")
    page = st.radio(
        "Section",
        ["Overview", "Data and pipeline", "Benchmarks", "Calculator"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Pre-call excludes duration. Post-call includes it as a leakage benchmark.")
    st.link_button("Source dataset", SOURCE)

if page == "Overview":
    pre = next(row for row in ARTIFACT["leaderboard"]["pre_call"] if row["model"] == "logistic")
    hero(
        "Who is worth the call?",
        "A term-deposit campaign from a Portuguese retail bank. The question is not who might subscribe; it is "
        "which contacts are worth dialing before the phone is picked up.",
        "CAMPAIGN ANALYTICS, 45,211 CONTACTS",
        [
            (f"{ARTIFACT['dataset']['rows']:,}", "contacts"),
            (f"{ARTIFACT['dataset']['positive_rate']:.1%}", "subscribed"),
            (f"{pre['roc_auc']:.3f}", "live pre-call ROC-AUC"),
            ("5", "models compared"),
        ],
    )
    paired = ARTIFACT["leakage"]["paired"]
    metrics([
        ("Outer folds", str(ARTIFACT["protocol"]["outer_splits"]), "Stratified, fixed seed", ""),
        ("Pre-call ROC-AUC", f"{paired['pre_call']['roc_auc']['mean']:.3f}", "Paired logistic, duration excluded", "cyan"),
        ("Post-call ROC-AUC", f"{paired['post_call']['roc_auc']['mean']:.3f}", "Paired logistic, duration included", "emerald"),
        ("Duration gap", f"+{paired['delta_roc_auc']:.3f}", "Duration-only AUC {:.3f}".format(ARTIFACT["leakage"]["duration_only"]["roc_auc"]), "amber"),
    ])

    section(
        "01",
        "The methodological order",
        "Raw exploration, then feature engineering, then outlier handling fitted inside each training fold. "
        "The order is part of the result, not decoration.",
    )
    left, middle, right, last = st.columns(4, gap="large")
    with left:
        st.markdown(
            '<div class="stage"><div class="stage-number">STAGE 01</div>'
            '<div class="stage-title">Raw data</div>'
            '<div class="stage-copy">Structure, summary, subscription mix, histogram, Q-Q and box plot for every numeric field.</div></div>',
            unsafe_allow_html=True,
        )
    with middle:
        st.markdown(
            '<div class="stage"><div class="stage-number">STAGE 02</div>'
            '<div class="stage-title">Feature engineering</div>'
            '<div class="stage-copy">The original drop-first one-hot matrix: 42 post-call columns, 41 pre-call columns.</div></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="stage"><div class="stage-number">STAGE 03</div>'
            '<div class="stage-title">Outlier handling</div>'
            '<div class="stage-copy">Winsorization, IQR capping and isolation forest are compared after engineering, inside the training folds.</div></div>',
            unsafe_allow_html=True,
        )
    with last:
        st.markdown(
            '<div class="stage"><div class="stage-number">STAGE 04</div>'
            '<div class="stage-title">Decision</div>'
            '<div class="stage-copy">Isotonic calibration, cumulative gains and a threshold tied to call cost and deposit margin.</div></div>',
            unsafe_allow_html=True,
        )

    section(
        "02",
        "The leakage result",
        "Duration is the length of the call. It is known only after the outcome is effectively decided, so a model that "
        "uses it can rank the past but cannot choose who to dial.",
    )
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(
            f'<p class="body-copy">The pre-call model excludes duration and scores <strong>{ARTIFACT["leakage"]["pre_call"]["metrics"]["roc_auc"]["mean"]:.3f}</strong> '
            f'ROC-AUC. The post-call benchmark scores <strong>{ARTIFACT["leakage"]["post_call"]["metrics"]["roc_auc"]["mean"]:.3f}</strong>. '
            f'A logistic model on duration alone reaches <strong>{ARTIFACT["leakage"]["duration_only"]["roc_auc"]:.3f}</strong>. '
            'That single column explains most of the gap.</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="body-copy">The toggle in Benchmarks keeps both views side by side. The calculator defaults to the pre-call view; '
            'the post-call view is available to inspect the inflation directly.</p>',
            unsafe_allow_html=True,
        )
    with right:
        panel("Pre-call", "The deployable view. All client history and campaign context, no post-dial field.")
        panel("Post-call", "The benchmark view. Duration is included to quantify leakage, not to rank a live campaign.")

    section(
        "03",
        "What was preserved",
        "The original exploratory panel and the two saved classifiers remain in the repository. The new study adds the validation "
        "layer and the campaign decision around them.",
    )
    left, middle, right = st.columns(3, gap="large")
    with left:
        panel("Original visuals", "Numeric and categorical structure, summary statistics, subscription pie, and the histogram, Q-Q and box plot trio.")
    with middle:
        panel("Original models", "Logistic regression and the small multilayer perceptron on the fixed saved split, still readable in the original-model panel.")
    with right:
        panel("New evidence", "Five-model comparison, fold-local outlier audit, calibration, gains, lift, confusion matrix and per-client contributions.")

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    st.markdown(
        '<p class="body-copy">Start with <strong>Data and pipeline</strong> for the full exploratory sequence, then '
        '<strong>Benchmarks</strong> for the leakage comparison, and <strong>Calculator</strong> for the cost-sensitive decision.</p>',
        unsafe_allow_html=True,
    )

elif page == "Data and pipeline":
    run_EDA_model(ARTIFACT)

elif page == "Benchmarks":
    run_ML_model(ARTIFACT)

else:
    run_calculator(ARTIFACT, SCHEMA)

footer(ARTIFACT)
