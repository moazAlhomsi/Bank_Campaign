"""Bank term-deposit response: explore the data, then score the campaign."""
import streamlit as st

from EDA_model import run_EDA_model
from ML_model import run_ML_model
from ui import hero, inject_theme

st.set_page_config(page_title="Bank campaign", page_icon="◍", layout="wide")
inject_theme()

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

elif choice == "Explore the data":
    run_EDA_model()

else:
    run_ML_model()
