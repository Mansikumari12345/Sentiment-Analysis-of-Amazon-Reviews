"""Streamlit client for the sentiment API.

This app does not load the model. It sends the review to the Flask API over
HTTP and shows what comes back, so the API and the UI are two separate
processes:

    terminal 1:  python api.py
    terminal 2:  streamlit run app.py
"""

import json
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "Models" / "metrics.json"
DEFAULT_API = "http://127.0.0.1:5000"

SAMPLES = {
    "Positive sample": (
        "Absolutely love this! The build quality is excellent and it arrived two days "
        "earlier than promised. Works exactly as described and the battery lasts all day."
    ),
    "Mixed but positive": (
        "The cable is a bit short and the manual is confusing, but it works well and "
        "the sound quality is better than I expected for this price."
    ),
    "Negative sample": (
        "Arrived broken and the box was already open. The plastic cracked on the first "
        "day and support never replied to my emails. Complete waste of money."
    ),
}

COLORS = {"negative": "#c0392b", "positive": "#1e8449"}

st.set_page_config(page_title="Review Sentiment Classifier", page_icon="🛍️", layout="centered")


@st.cache_data
def load_metrics():
    if METRICS.exists():
        return json.loads(METRICS.read_text(encoding="utf-8"))
    return {}


with st.sidebar:
    st.subheader("API connection")
    api_url = st.text_input("Flask API URL", value=DEFAULT_API).rstrip("/")
    if st.button("Check API", use_container_width=True):
        try:
            response = requests.get(f"{api_url}/health", timeout=5)
            if response.ok:
                info = response.json()
                st.success(f"Connected - model: {info.get('model')}")
            else:
                st.error(f"API replied {response.status_code}: {response.text[:200]}")
        except requests.RequestException as error:
            st.error(f"Cannot reach the API at {api_url}\n\n{error}")
    st.caption("Start it in another terminal with `python api.py`.")

st.title("Review Sentiment Classifier")
st.write(
    "Paste a product review and the model predicts whether it is **negative** or "
    "**positive**, with a confidence score. The prediction comes from the Flask API "
    "over HTTP, not from this page."
)

metrics = load_metrics()

if "review_text" not in st.session_state:
    st.session_state.review_text = SAMPLES["Positive sample"]

st.write("**Try one of these:**")
for column, (name, sample) in zip(st.columns(3), SAMPLES.items()):
    if column.button(name, use_container_width=True):
        st.session_state.review_text = sample

review = st.text_area("Review text", key="review_text", height=150)
predict_clicked = st.button("Predict sentiment", type="primary")

if predict_clicked:
    if not review.strip():
        st.warning("Type a review first, or pick one of the samples above.")
    else:
        try:
            response = requests.post(
                f"{api_url}/predict", json={"review": review}, timeout=15
            )
        except requests.RequestException as error:
            st.error(
                "Could not reach the API. Is `python api.py` running in its own "
                f"terminal?\n\nDetails: {error}"
            )
        else:
            if response.status_code == 200:
                result = response.json()
                label = result["label"]
                st.markdown(
                    f"<div style='padding:14px 18px;border-radius:10px;background:#f4f6f7;"
                    f"border-left:6px solid {COLORS.get(label, '#555')};'>"
                    f"<span style='font-size:15px;color:#555;'>Predicted sentiment</span><br>"
                    f"<span style='font-size:30px;font-weight:700;"
                    f"color:{COLORS.get(label, '#555')};'>{label.capitalize()}</span>"
                    f"<span style='font-size:17px;color:#555;'> &nbsp;confidence "
                    f"{result['confidence']:.1%}</span></div>",
                    unsafe_allow_html=True,
                )
                st.write("")
                st.write("**Score for each class**")
                for name in ["negative", "positive"]:
                    value = result["probabilities"].get(name, 0.0)
                    st.progress(min(max(value, 0.0), 1.0),
                                text=f"{name.capitalize()}: {value:.1%}")
                st.caption(f"Served by the API using **{result.get('model', 'model')}**.")
            else:
                detail = response.json().get("error", response.text)
                st.error(f"The API refused this request ({response.status_code}): {detail}")

st.divider()

with st.expander("How the model works"):
    st.markdown(
        """
1. **Clean the text** - lowercase, remove HTML tags, links and punctuation.
2. **TF-IDF features** - each review becomes a vector of word and two-word
   phrase weights.
3. **Classifier** - six models were compared on the same split; the best one by
   macro F1 is served by the API.
4. **Labels** - 1-2 star reviews are *negative*, 4-5 star reviews are
   *positive*. Three-star reviews were left out of training because they are
   mixed and would teach the model to guess.
        """
    )
    if metrics:
        st.write(
            f"Trained on **{metrics['train_rows']:,}** reviews and scored on a held-out "
            f"set of **{metrics['test_rows']:,}** reviews. Best model: "
            f"**{metrics['best_model']}**, test accuracy "
            f"**{metrics['test_accuracy']:.2%}**, macro F1 "
            f"**{metrics['test_macro_f1']:.3f}**."
        )
        comparison = metrics.get("model_comparison", [])
        if comparison:
            st.write("**Model comparison (held-out test set)**")
            st.dataframe(
                [
                    {
                        "Model": row["model"],
                        "Accuracy": round(row["accuracy"], 4),
                        "Macro F1": round(row["macro_f1"], 4),
                        "F1 negative": round(row["f1_negative"], 4),
                        "F1 positive": round(row["f1_positive"], 4),
                        "Fit time (s)": row["fit_seconds"],
                    }
                    for row in comparison
                ],
                use_container_width=True,
                hide_index=True,
            )

st.caption(
    "Academic project. TF-IDF features on the Amazon Reviews Multi (English) dataset, "
    "served by a Flask API and called from this Streamlit client over HTTP."
)
