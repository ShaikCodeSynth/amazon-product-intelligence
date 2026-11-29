"""Home page: what the app does and a summary of the model."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find app/common.py

from common import load_service_or_stop, page_setup  # noqa: E402

cfg = page_setup("Home")
service = load_service_or_stop()
meta = service.metadata
scores = meta["test_scores"]

st.title(f"{cfg['app']['icon']} {cfg['app']['title']}")
st.markdown(
    f"Predicts whether an Amazon product will be **highly rated "
    f"({meta['goal'].replace('>=', '≥')})** from its price, discount, popularity, category "
    "and the titles customers wrote in their reviews."
)

st.subheader("The model")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", meta["model"].replace("_", " ").title())
c2.metric("Accuracy (test)", f"{scores['accuracy']:.0%}", help="Share of right predictions "
          "on products the model never saw. Always guessing 'not high' gives 54%.")
c3.metric("F1 score (test)", f"{scores['f1']:.2f}", help="Balance of precision and recall; "
          "1.0 is perfect.")
c4.metric("ROC-AUC (test)", f"{scores['roc_auc']:.2f}", help="0.5 = guessing, 1.0 = perfect "
          "ranking of high above not-high products.")
st.caption(f"Trained on {meta['trained_on_rows']:,} products · saved {meta['saved_at']} · "
           f"scikit-learn {meta['scikit_learn']}")

st.subheader("How to use it")
st.markdown(
    "- **Predict Product** - fill in one product and get a prediction with the words that "
    "drove it.\n"
    "- **Batch Predict** - upload a CSV with many products and download the predictions.\n"
    "- **Model Info** - scores, charts and the limits of the model."
)
st.info(f"About {round(scores['accuracy'] * 10)} in 10 predictions are right. Use the result as a screening aid, not a "
        "final decision. The model learns from reviews, so it suits products that already "
        "have reviews.")
