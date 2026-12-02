"""Exploratory panel for the Portuguese bank marketing data."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import scipy.stats as stats
import streamlit as st

PLOT_LAYOUT = dict(
    paper_bgcolor="#0D1219",
    plot_bgcolor="#0D1219",
    font=dict(color="#94A6BB", size=11),
    margin=dict(l=10, r=10, t=40, b=10),
)


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv("data/Bank_Portugal.csv")


@st.cache_data(show_spinner=False)
def load_trimmed():
    return pd.read_csv("data/TrimmedOutlierTrainSet.csv")


def run_EDA_model() -> None:
    df = load_data()
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = df.select_dtypes(exclude=np.number).columns.tolist()

    st.markdown("## Before the model, the data")
    st.markdown(
        "45,211 phone contacts from a Portuguese retail bank, 2008 to 2010. The target is "
        "whether the client subscribed to a term deposit. Everything else is either client "
        "history or a property of the call itself."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Numeric columns", len(numeric))
    col3.metric("Categorical columns", len(categorical))

    engineering = st.sidebar.radio(
        "Dataset", ["Pre-engineering", "Post-engineering"], key="eda_engineering"
    )

    tab_structure, tab_outliers = st.tabs(["Structure", "Distributions"])

    with tab_structure:
        left, right = st.columns(2)
        with left:
            st.markdown("**Numeric variables**")
            st.write(", ".join(numeric))
        with right:
            st.markdown("**Categorical variables**")
            st.write(", ".join(categorical))

        st.markdown("#### Summary statistics")
        st.dataframe(df[numeric].describe().round(2), width="stretch")

        st.markdown("#### Missing values")
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            st.caption("No missing values in the raw file.")
        else:
            st.dataframe(missing.rename("missing"), width="stretch")

        st.markdown("#### Subscription rate")
        target = df["subscribe"].value_counts().rename_axis("subscribed").reset_index(name="contacts")
        figure = px.pie(target, names="subscribed", values="contacts", hole=0.55,
                        color_discrete_sequence=["#22D3EE", "#10B981"])
        figure.update_layout(**PLOT_LAYOUT)
        st.plotly_chart(figure, width="stretch")

    with tab_outliers:
        frame = df if engineering == "Pre-engineering" else load_trimmed()
        st.caption(
            "The post-engineering view reads TrimmedOutlierTrainSet.csv, where extreme values "
            "were capped. Compare the tails before and after."
        )
        option = st.selectbox("Variable", numeric, key="eda_variable")

        histogram = px.histogram(frame, x=option, nbins=50, title=f"{option}, raw distribution",
                                 color_discrete_sequence=["#22D3EE"])
        histogram.update_layout(**PLOT_LAYOUT)
        st.plotly_chart(histogram, width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            box = px.box(frame, y=option, title="Box plot", color_discrete_sequence=["#10B981"])
            box.update_layout(**PLOT_LAYOUT)
            st.plotly_chart(box, width="stretch")
        with col_b:
            fig, ax = plt.subplots(figsize=(5.0, 3.2), dpi=130)
            fig.patch.set_facecolor("#0D1219")
            ax.set_facecolor("#0D1219")
            stats.probplot(frame[option].dropna(), dist="norm", plot=ax)
            ax.set_title("Normal Q-Q", color="#E8EEF6", fontsize=10)
            ax.set_xlabel("Theoretical quantiles", color="#94A6BB", fontsize=8)
            ax.set_ylabel("Sample quantiles", color="#94A6BB", fontsize=8)
            ax.tick_params(colors="#94A6BB", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#1E2938")
            st.pyplot(fig)
            plt.close(fig)

        st.caption(
            "A Q-Q plot that bends away from the line at both ends says the variable has fatter "
            "tails than a normal distribution. For balance and duration that is expected."
        )
