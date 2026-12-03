"""Bank term-deposit response: explore the data, then score the campaign."""
import pandas as pd
import streamlit as st

from EDA_model import run_EDA_model
from ML_model import run_ML_model
from ui import counter_band, hero, inject_theme, methodology

st.set_page_config(page_title="Bank campaign", page_icon="◍", layout="wide")
inject_theme()


@st.cache_data(show_spinner=False)
def campaign_facts() -> tuple[int, int, int]:
    """Counts read off the shipped files, so the header cannot drift from the data."""
    with open("data/Bank_Portugal.csv", "rb") as fh:
        contacts = sum(1 for _ in fh) - 1
    y_train = pd.read_csv("data/y_train.csv").iloc[:, 1].to_numpy()
    y_test = pd.read_csv("data/y_test.csv").iloc[:, 1].to_numpy()
    features = len(pd.read_csv("data/x_train.csv", nrows=1).columns) - 1
    return contacts, int(y_train.sum() + y_test.sum()), features

with st.sidebar:
    st.markdown("### Bank campaign")
    choice = st.radio("Section", ["About", "Explore the data", "Models"], label_visibility="collapsed")
    st.markdown("---")
    st.caption("UCI Bank Marketing, Portugal. 45,211 contacts.")

if choice == "About":
    hero(
        "Who picks up the phone?",
        "A term-deposit campaign run by phone, scored by two classifiers. The useful question "
        "is not who might subscribe. It is which contacts are worth the call.",
    )
    st.markdown(
        "The campaign data covers 45,211 contacts between 2008 and 2010. Most of them said no. "
        "About 11% opened a term deposit, and that imbalance shapes every choice in the model: "
        "accuracy is a poor guide, and the threshold is a business decision."
    )

    contacts, subscribers, features = campaign_facts()
    counter_band(
        [
            ("Contacts", contacts, "cold calls, 2008-2010"),
            ("Subscribed", subscribers, "opened a term deposit"),
            ("Features", features, "after one-hot encoding"),
        ]
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Client attributes")
        st.markdown(
            "- age, job, marital status, education\n"
            "- credit default, housing loan, personal loan\n"
            "- average yearly balance"
        )
        st.markdown("#### This campaign")
        st.markdown(
            "- contact type, day, month, call duration\n"
            "- number of contacts in this campaign"
        )
    with col2:
        st.markdown("#### Previous campaign")
        st.markdown(
            "- days since the last contact\n"
            "- number of earlier contacts\n"
            "- outcome of the previous campaign"
        )
        st.markdown("#### Target")
        st.markdown("`subscribe`: yes if the client opened a term deposit.")

    st.markdown("---")
    st.markdown(
        "One warning about `duration`. It is the length of the call, and it is only known after "
        "the call ends. A model that leans on it looks excellent and cannot be used to decide "
        "who to call. The app keeps it because the saved models were trained with it, and says "
        "so rather than quietly dropping a feature."
    )
    st.link_button("Source dataset", "https://archive.ics.uci.edu/dataset/222/bank+marketing")

    methodology(
        "How the scores are produced",
        "Two classifiers were trained on a stratified split of the 45,211 contacts: a "
        "logistic regression and a small multi-layer perceptron, both on 42 one-hot "
        "encoded features. The saved models are loaded as they were trained; the app "
        "does not refit them on every visit.\n\n"
        "The slider moves the decision threshold, not the model. A contact is called when "
        "the predicted probability clears the threshold, so the precision and recall you "
        "see are the arithmetic consequence of that choice on the held-out rows.\n\n"
        "`duration` is kept in the feature set because the saved models were trained with "
        "it. It is only known after a call ends, so a production campaign would have to "
        "drop it and accept a lower AUC.",
    )

elif choice == "Explore the data":
    run_EDA_model()

else:
    run_ML_model()
