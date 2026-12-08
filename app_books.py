# app_books.py
# Lightweight Streamlit app: deployable on Streamlit Community Cloud (< 200 MB RAM).
import json
import os
import pickle

import pandas as pd
import streamlit as st

from src.data import make_model_text

BASE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(BASE, "artifacts")
MIN_WORDS = 15                       # same minimum as the scraper

st.set_page_config(page_title="Book Category Predictor", page_icon="📚")


@st.cache_resource
def load_model():
    """Load the trained pipeline once and reuse it for every request."""
    with open(os.path.join(ART, "best_model.pkl"), "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_config():
    with open(os.path.join(ART, "config.json")) as f:
        return json.load(f)


@st.cache_data
def load_csv(name, index_col=None):
    return pd.read_csv(os.path.join(ART, name), index_col=index_col)


@st.cache_data
def load_text(name):
    with open(os.path.join(ART, name)) as f:
        return f.read()


model = load_model()
config = load_config()
classes = list(config["categories"])

st.title("Book Category Predictor")
st.write("Enter the book title and paste its description. The model uses both to estimate the genre.")
st.warning(
    f"This model was trained on {config['total_size']} book descriptions from "
    f"books.toscrape.com across {len(classes)} genres. "
    "Overlapping genres (such as Fiction & Literature and Mystery & Thriller) can still be confused."
)

title = st.text_input("Book title", placeholder="Enter the book title")
text = st.text_area("Book description", height=200, placeholder="Paste at least 15 words here...")

if st.button("Predict category"):
    word_count = len(text.split())
    if word_count < MIN_WORDS:
        st.error(f"Please enter at least {MIN_WORDS} words ({word_count} entered).")
    else:
        model_text = make_model_text(title, text)
        probs = model.predict_proba([model_text])[0]
        top = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:3]
        best_label, best_p = top[0]
        second_label, second_p = top[1]
        gap = best_p - second_p
        if gap < 0.10:
            st.warning(
                f"Uncertain prediction: {best_label} ({best_p:.0%}) vs. "
                f"{second_label} ({second_p:.0%}) — top-2 margin is only {gap:.0%}."
            )
        else:
            st.success(f"Predicted category: {best_label} ({best_p:.0%} probability, +{gap:.0%} over #2)")

        top_df = pd.DataFrame(top, columns=["Category", "Probability"])
        top_df["Probability"] = top_df["Probability"].map(lambda p: f"{p:.1%}")
        st.write("Top 3 predictions:")
        st.dataframe(top_df, hide_index=True)

st.divider()
st.subheader("Model details")
st.write(f"**Best model (chosen by cross-validation):** {config['best_model']}")
st.write(
    f"Trained on {config['train_size']} books and tested on {config['test_size']} books "
    f"across {len(classes)} genres."
)
if "test_accuracy" in config:
    st.write(
        f"Held-out test accuracy: {config['test_accuracy']:.0%}; "
        f"5-fold cross-validation accuracy: {config['cv_accuracy_mean']:.0%} "
        f"(±{config['cv_accuracy_std']:.0%}). Individual prediction probabilities "
        "are confidence estimates and can be below the overall accuracy."
    )

st.subheader("Model comparison")
st.dataframe(load_csv("metrics.csv"), hide_index=True)

st.subheader("Confusion matrix")
st.caption("Rows are the true category, columns are the predicted category. Test set only.")
st.dataframe(load_csv("confusion_matrix.csv", index_col=0))

st.subheader("Per-category report")
st.code(load_text("classification_report.txt"))
