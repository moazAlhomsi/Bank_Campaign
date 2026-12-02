"""Evaluate the two saved classifiers at a threshold you choose."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)

from ui import inject_theme  # noqa: F401  (theme is injected by the shell)


@st.cache_data(show_spinner=False)
def load_split():
    x_train = pd.read_csv("data/x_train.csv").iloc[:, 1:]
    x_test = pd.read_csv("data/x_test.csv").iloc[:, 1:]
    y_train = pd.read_csv("data/y_train.csv").iloc[:, 1].to_numpy().ravel()
    y_test = pd.read_csv("data/y_test.csv").iloc[:, 1].to_numpy().ravel()
    return x_train, x_test, y_train, y_test


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    import joblib

    return joblib.load(path)


MODELS = {
    "Logistic regression": ("model/LogisticRegression.pkl",
                            "A linear model on 42 encoded features. Cheap, readable and hard to "
                            "beat when the features are already one-hot encoded."),
    "Multi-layer perceptron": ("model/MLPClassifier.pkl",
                               "A small feed-forward network. It finds interactions the linear "
                               "model cannot, at the cost of being harder to explain."),
}


def _scores(model, x, y, threshold: float) -> dict:
    proba = model.predict_proba(x)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pred": pred,
        "proba": proba,
    }


def run_ML_model() -> None:
    st.markdown("## Score the campaign")
    x_train, x_test, y_train, y_test = load_split()
    st.markdown(
        f"Both models were trained on {len(x_train):,} contacts and tested on {len(x_test):,}. The positive class "
        "is a term deposit subscribed. That class is about 11% of the data, so the threshold "
        "you pick matters more than the algorithm you pick."
    )
    choice = st.selectbox("Model", list(MODELS))
    path, note = MODELS[choice]
    model = load_model(path)
    st.markdown(f'<p class="note">{note}</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Train rows", f"{len(x_train):,}")
    col2.metric("Test rows", f"{len(x_test):,}")
    col3.metric("Subscribed in test", f"{int(y_test.sum()):,} ({y_test.mean():.1%})")

    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="A contact is called when the predicted probability is at or above this value.",
    )

    test = _scores(model, x_test, y_test, threshold)
    train = _scores(model, x_train, y_train, threshold)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC AUC", f"{test['auc']:.3f}")
    m2.metric("Precision", f"{test['precision']:.1%}")
    m3.metric("Recall", f"{test['recall']:.1%}")
    m4.metric("F1", f"{test['f1']:.3f}")

    st.markdown(
        f"At a threshold of {threshold:.2f}, the model flags {int(test['pred'].sum()):,} of "
        f"{len(y_test):,} test contacts. Of those, {int(((test['pred'] == 1) & (y_test == 1)).sum()):,} "
        "actually subscribed."
    )

    tab_curve, tab_matrix, tab_report = st.tabs(["ROC curve", "Confusion matrix", "Report"])

    with tab_curve:
        fig, ax = plt.subplots(figsize=(5.4, 3.8), dpi=130)
        fig.patch.set_facecolor("#0D1219")
        ax.set_facecolor("#0D1219")
        RocCurveDisplay.from_estimator(
            model, x_test, y_test, ax=ax, name=choice,
            curve_kwargs={"color": "#22D3EE"},
        )
        ax.plot([0, 1], [0, 1], color="#334155", linewidth=1, linestyle="--")
        ax.set_title("True positive rate against false positive rate", color="#E8EEF6", fontsize=10)
        ax.tick_params(colors="#94A6BB", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#1E2938")
        ax.legend(fontsize=8, facecolor="#0D1219", edgecolor="#1E2938", labelcolor="#E8EEF6")
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"AUC on train is {train['auc']:.3f} and on test {test['auc']:.3f}. A gap that size "
            "is expected at this sample size; a much larger one would be a warning."
        )

    with tab_matrix:
        matrix = confusion_matrix(y_test, test["pred"], labels=[0, 1])
        st.dataframe(
            pd.DataFrame(
                matrix,
                index=["actual no", "actual yes"],
                columns=["predicted no", "predicted yes"],
            ),
            width="stretch",
        )
        st.caption("Moving the threshold trades precision against recall. There is no free setting.")

    with tab_report:
        report = classification_report(
            y_test, test["pred"], output_dict=True, zero_division=0
        )
        table = pd.DataFrame(report).T
        st.dataframe(table.round(3), width="stretch")

    with st.expander("Model card"):
        st.markdown(
            f"- Logistic regression: AUC {_scores(load_model(MODELS['Logistic regression'][0]), x_test, y_test, 0.5)['auc']:.3f} at 0.50\n"
            f"- MLP classifier: AUC {_scores(load_model(MODELS['Multi-layer perceptron'][0]), x_test, y_test, 0.5)['auc']:.3f} at 0.50\n"
            "- Features: 42 columns after one-hot encoding, index column dropped\n"
            "- Target: `subscribe`, 1 for a term deposit"
        )
        st.caption(
            "The pickles were trained with scikit-learn 1.1 and load under 1.7. The coefficients "
            "are unchanged; only the loader version differs."
        )

    st.markdown("---")
    st.caption(
        "A model that ranks contacts is not a campaign. The bank still has to call, and the "
        "call itself changes the outcome."
    )
