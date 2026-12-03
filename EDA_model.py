"""Raw exploration, feature engineering and fold-local outlier diagnostics."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import scipy.stats as stats
import streamlit as st

import ui
from bank_features import RAW_CATEGORICAL, RAW_NUMERIC, TARGET, load_raw

NUMERIC_LABELS = {
    "age": "Age",
    "balance": "Balance",
    "day": "Day of month",
    "duration": "Call duration",
    "campaign": "Contacts this campaign",
    "pdays": "Days since previous contact",
    "previous": "Previous contacts",
}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return load_raw()


def _qq_frame(series: pd.Series) -> tuple[pd.DataFrame, float, float]:
    clean = series.dropna().astype(float)
    (osm, osr), (slope, intercept, _) = stats.probplot(clean, dist="norm")
    frame = pd.DataFrame({"theoretical": osm, "ordered": osr})
    return frame, float(slope), float(intercept)


def _histogram(frame: pd.DataFrame, column: str, title: str, color: str = ui.CYAN):
    chart = (
        alt.Chart(frame)
        .mark_bar(size=8, opacity=0.85, color=color)
        .encode(
            x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=38), title=NUMERIC_LABELS.get(column, column)),
            y=alt.Y("count():Q", title="Contacts"),
            tooltip=[alt.Tooltip(f"{column}:Q", bin=alt.Bin(maxbins=38)), "count():Q"],
        )
        .properties(title=title)
    )
    return ui.chart_style(chart, 260)


def _qq_chart(frame: pd.DataFrame, column: str, title: str):
    scatter = (
        alt.Chart(frame)
        .mark_circle(size=9, color=ui.CYAN, opacity=0.55)
        .encode(
            x=alt.X("theoretical:Q", title="Normal theoretical quantiles"),
            y=alt.Y("ordered:Q", title="Ordered values"),
            tooltip=["theoretical:Q", "ordered:Q"],
        )
    )
    line = (
        alt.Chart(frame)
        .mark_line(color=ui.EMERALD, strokeWidth=1.4)
        .encode(x="theoretical:Q", y="ordered:Q")
    )
    return ui.chart_style((scatter + line).properties(title=title), 280)


def _box_chart(frame: pd.DataFrame, column: str, title: str):
    chart = (
        alt.Chart(frame)
        .mark_boxplot(size=34, color=ui.EMERALD, extent="min-max")
        .encode(
            x=alt.X(f"{column}:Q", title=NUMERIC_LABELS.get(column, column)),
            tooltip=[f"{column}:Q"],
        )
        .properties(title=title)
    )
    return ui.chart_style(chart, 180)


def _raw_structure(df: pd.DataFrame) -> None:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = df.select_dtypes(exclude=np.number).columns.tolist()
    ui.metrics([
        ("Rows", f"{len(df):,}", "One row per contact", ""),
        ("Subscribed", f"{(df[TARGET] == 'yes').mean():.1%}", f"{int((df[TARGET] == 'yes').sum()):,} term deposits", "emerald"),
        ("Numeric columns", str(len(numeric)), "Continuous and count fields", "cyan"),
        ("Categorical columns", str(len(categorical)), "Client and campaign context", ""),
    ])
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### Numeric columns")
        st.write(", ".join(numeric))
        st.markdown("#### Categorical columns")
        st.write(", ".join(categorical))
    with right:
        st.markdown("#### Summary statistics")
        st.dataframe(df[numeric].describe().round(2), width="stretch")
    st.markdown('<p class="caption">No rows are dropped and the raw file has no missing cells. The target is <code>subscribe</code>; the positive class is a completed term deposit.</p>', unsafe_allow_html=True)


def _subscription_mix(df: pd.DataFrame) -> None:
    left, right = st.columns([1, 1.4], gap="large")
    target = df[TARGET].value_counts().rename_axis("outcome").reset_index(name="contacts")
    with left:
        pie = (
            alt.Chart(target)
            .mark_arc(innerRadius=72, outerRadius=130)
            .encode(
                theta=alt.Theta("contacts:Q", stack=True),
                color=alt.Color("outcome:N", title=None,
                                scale=alt.Scale(domain=["yes", "no"], range=[ui.EMERALD, ui.CYAN]),
                                legend=None),
                tooltip=["outcome:N", "contacts:Q"],
            )
            .properties(title="Subscription mix")
        )
        st.altair_chart(ui.chart_style(pie, 280), width="stretch")
        st.markdown('<p class="caption">Green is a completed term deposit; cyan is no deposit. Hover a segment for the count.</p>', unsafe_allow_html=True)
    with right:
        rate = (
            df.assign(subscribed=(df[TARGET] == "yes").astype(int))
            .groupby("job", as_index=False)["subscribed"].mean()
            .sort_values("subscribed", ascending=False)
        )
        rate["share"] = rate["subscribed"] * 100
        chart = (
            alt.Chart(rate)
            .mark_bar(size=12, color=ui.CYAN)
            .encode(
                x=alt.X("share:Q", title="Subscribed within job group (%)"),
                y=alt.Y("job:N", title=None, sort="-x"),
                tooltip=["job:N", alt.Tooltip("share:Q", format=".1f")],
            )
            .properties(title="Subscription rate by job")
        )
        st.altair_chart(ui.chart_style(chart, 300), width="stretch")
    st.markdown('<p class="caption">The bar chart is descriptive. It does not adjust for contact month, campaign intensity or the outcome of an earlier call.</p>', unsafe_allow_html=True)


def _variable_diagnostics(df: pd.DataFrame) -> None:
    st.markdown("#### One variable at a time")
    st.markdown(
        '<p class="body-copy">The original panel paired a histogram, a normal Q-Q plot and a box plot for every numeric variable. '
        'Keep all three in view: the histogram shows shape, the Q-Q plot shows tail departure from a normal reference, and the box plot locates the median and extremes.</p>',
        unsafe_allow_html=True,
    )
    variable = st.selectbox("Variable", RAW_NUMERIC, format_func=lambda value: NUMERIC_LABELS.get(value, value), key="raw_variable")
    frame, slope, intercept = _qq_frame(df[variable])
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.altair_chart(_histogram(df, variable, "Histogram, raw values"), width="stretch")
    with right:
        st.altair_chart(_box_chart(df, variable, "Box plot, raw values"), width="stretch")
        st.markdown(
            f'<p class="caption">Median {df[variable].median():,.1f}. Interquartile range {df[variable].quantile(.25):,.1f} to '
            f'{df[variable].quantile(.75):,.1f}. Fitted normal line slope {slope:.2f}.</p>',
            unsafe_allow_html=True,
        )
    st.altair_chart(_qq_chart(frame, variable, "Normal Q-Q, raw values"), width="stretch")
    st.markdown(
        '<p class="caption">A Q-Q curve that bends away from the line at either end says the tails are heavier or lighter than normal. '
        'That is expected for balance, duration and previous-contact counts.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("#### All numeric fields, side by side")
    sample = df.sample(min(700, len(df)), random_state=42)
    melted = sample[RAW_NUMERIC].melt(var_name="variable", value_name="value")
    small_multiples = (
        alt.Chart(melted)
        .mark_boxplot(size=18, color=ui.EMERALD, extent="min-max")
        .encode(
            x=alt.X("value:Q", title=None),
            y=alt.Y("variable:N", title=None, axis=None),
            tooltip=["variable:N", alt.Tooltip("value:Q", format=",.1f")],
        )
        .properties(width=118, height=150)
        .facet(column=alt.Column("variable:N", title=None))
        .resolve_scale(x="independent")
    )
    st.altair_chart(ui.facet_style(small_multiples), width="stretch")
    st.markdown(
        '<p class="caption">Each field keeps its own scale and the strip uses a 700-contact sample to stay light in the browser. '
        'The selector above carries the full histogram, Q-Q and box trio on every row; this strip keeps every numeric distribution visible at once.</p>',
        unsafe_allow_html=True,
    )


def _feature_stage(artifact: dict) -> None:
    ui.section(
        "02",
        "Feature engineering",
        "The original project used pandas one-hot encoding with drop_first=True. That produced 42 model columns, "
        "including duration. The pre-call view removes duration and keeps 41. No target-derived column enters the matrix.",
    )
    left, middle, right = st.columns(3, gap="large")
    with left:
        ui.panel("Raw schema", f"{artifact['dataset']['columns']} raw columns: seven numeric fields and nine categorical fields. "
                                "The target is kept outside the matrix.")
    with middle:
        ui.panel("Encoding", f"{artifact['feature_engineering']['original_encoded_columns']} columns after one-hot encoding. "
                            "The first category of each categorical field is the reference level.")
    with right:
        ui.panel("Two views", f"{len(artifact['feature_engineering']['pre_call_features'])} pre-call columns and "
                              f"{len(artifact['feature_engineering']['post_call_features'])} post-call columns. "
                              "Only duration separates them.")
    st.markdown("#### Reference levels and field groups")
    baseline = pd.DataFrame(
        [{"Field": field, "Reference level": level} for field, level in artifact["feature_engineering"]["dropped_baselines"].items()]
    )
    st.dataframe(baseline, hide_index=True, width="stretch")
    st.markdown(
        '<p class="caption">The encoded matrix is deterministic. Category levels are fixed from the full raw schema, so a live row cannot reorder columns.</p>',
        unsafe_allow_html=True,
    )


def _outlier_stage(artifact: dict, df: pd.DataFrame) -> None:
    ui.section(
        "03",
        "Outlier handling after engineering",
        "Winsorization is the fixed handling, chosen before scoring. The alternative methods are compared by inner "
        "training cross-validation inside each outer training fold; outer test rows never choose a bound or a threshold. "
        "The view below is the descriptive before-and-after on the full file.",
    )
    mode = st.radio("View", ["pre_call", "post_call"],
                    format_func=lambda value: "Pre-call" if value == "pre_call" else "Post-call",
                    horizontal=True, key="outlier_mode")
    chosen = artifact["outliers"][mode]["chosen"]
    st.markdown(
        f'<p class="body-copy">The campaign models use <strong>{chosen}</strong>. It was fixed before test scoring; '
        "the table is an inner training-CV comparison, not an outer test score. Fold-level counts for the fixed method "
        "are shown at the bottom of this section.</p>",
        unsafe_allow_html=True,
    )
    methods = []
    for method in ["none", "winsor", "iqr", "iforest"]:
        block = artifact["outliers"][mode][method]
        summary = block["summary"]
        methods.append({
            "Method": method,
            "Inner PR-AUC": summary["pr_auc"]["mean"],
            "Inner ROC-AUC": summary["roc_auc"]["mean"],
            "Inner Brier, raw": summary["brier"]["mean"],
            "Capped rows, mean": np.mean([row["capped_rows"] for row in block["folds"]]),
            "Removed rows, mean": np.mean([row["removed_rows"] for row in block["folds"]]),
        })
    st.dataframe(
        pd.DataFrame(methods),
        hide_index=True,
        width="stretch",
        column_config={
            "Inner PR-AUC": st.column_config.NumberColumn(format="%.3f"),
            "Inner ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
            "Inner Brier, raw": st.column_config.NumberColumn(format="%.3f"),
            "Capped rows, mean": st.column_config.NumberColumn(format="%.0f"),
            "Removed rows, mean": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    st.markdown('<p class="caption">The comparison model is the uncalibrated logistic anchor, so its inner Brier is higher than the calibrated benchmark Brier by design. Every benchmark model uses the fixed winsorization; this table does not choose it.</p>', unsafe_allow_html=True)

    numeric = [column for column in RAW_NUMERIC if not (mode == "pre_call" and column == "duration")]
    variable = st.selectbox("Engineered numeric variable", numeric, format_func=lambda value: NUMERIC_LABELS.get(value, value), key=f"outlier_variable_{mode}")
    lower = float(df[variable].quantile(0.01))
    upper = float(df[variable].quantile(0.99))
    after = df[variable].clip(lower, upper)
    comparison = pd.DataFrame({
        "stage": ["before", "after"],
        "mean": [df[variable].mean(), after.mean()],
        "std": [df[variable].std(), after.std()],
        "min": [df[variable].min(), after.min()],
        "max": [df[variable].max(), after.max()],
        "p01": [df[variable].quantile(.01), after.quantile(.01)],
        "p99": [df[variable].quantile(.99), after.quantile(.99)],
    }).set_index("stage")
    st.dataframe(comparison.round(2), width="stretch")
    plot_frame = pd.concat([
        pd.DataFrame({variable: df[variable], "stage": "before"}),
        pd.DataFrame({variable: after, "stage": "after"}),
    ])
    overlay = (
        alt.Chart(plot_frame)
        .mark_bar(opacity=0.48, binSpacing=0)
        .encode(
            x=alt.X(f"{variable}:Q", bin=alt.Bin(maxbins=50), title=NUMERIC_LABELS.get(variable, variable)),
            y=alt.Y("count():Q", stack=None, title="Contacts"),
            color=alt.Color("stage:N", title="Values", scale=alt.Scale(domain=["before", "after"], range=[ui.MUTED, ui.EMERALD])),
        )
    )
    st.altair_chart(ui.chart_style(overlay, 300), width="stretch")

    tab_hist, tab_qq, tab_box = st.tabs(["Post-engineering histogram", "Post-engineering Q-Q", "Post-engineering box"])
    post_frame = df.copy()
    post_frame[variable] = after
    with tab_hist:
        st.altair_chart(_histogram(post_frame, variable, "Capped distribution", ui.EMERALD), width="stretch")
    with tab_qq:
        qq_frame, slope, _ = _qq_frame(post_frame[variable])
        st.altair_chart(_qq_chart(qq_frame, variable, "Normal Q-Q, capped values"), width="stretch")
        st.markdown(f'<p class="caption">Reference slope after capping: {slope:.2f}.</p>', unsafe_allow_html=True)
    with tab_box:
        st.altair_chart(_box_chart(post_frame, variable, "Box plot, capped values"), width="stretch")

    chosen_block = artifact["outliers"][mode][chosen]
    folds = pd.DataFrame([
        {"Fold": row["fold"], "Capped rows": row["capped_rows"], "Removed rows": row["removed_rows"],
         "Training rows": row["n_train"], "Inner validation rows": row["n_valid"]}
        for row in chosen_block["folds"]
    ])
    st.markdown("#### Fold-local audit")
    st.dataframe(folds, hide_index=True, width="stretch")
    st.markdown(
        '<p class="caption">The overlay, tabs and exported distributions use fixed 1st and 99th percentile clipping, the same handling as the campaign models. '
        'Isolation-forest removal changes the row count; winsorization and IQR capping keep every row and change only the tails. '
        'The comparison table above is inner training CV only; no outer test row selects the method.</p>',
        unsafe_allow_html=True,
    )


def run_EDA_model(artifact: dict) -> None:
    df = load_data()
    ui.section(
        "01",
        "Raw exploration",
        "The raw file is the source of truth: 45,211 contacts, 17 columns and a binary response. The target is imbalanced, "
        "so the response rate matters more than raw accuracy.",
    )
    _raw_structure(df)
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    _subscription_mix(df)
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    _variable_diagnostics(df)
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    _feature_stage(artifact)
    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    _outlier_stage(artifact, df)
