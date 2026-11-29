"""Model information: scores, charts and limits."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find app/common.py

from common import load_service_or_stop, page_setup  # noqa: E402

cfg = page_setup("Model Info")
service = load_service_or_stop()
meta = service.metadata
paths = cfg["paths"]
LABELS = {"baseline": "Baseline", "logistic_regression": "Logistic regression",
          "random_forest": "Random forest"}

st.title("Model information")
st.markdown(f"**Goal:** predict `{meta['goal']}` · **Chosen model:** "
            f"{LABELS.get(meta['model'], meta['model'])} (highest cross-validated F1)")

comparison_file = paths["metrics_dir"] / "model_comparison.csv"
if comparison_file.exists():
    st.subheader("Model comparison (test set)")
    table = pd.read_csv(comparison_file)
    table["model"] = table["model"].map(LABELS).fillna(table["model"])
    cols = {"model": "Model", "cv_f1_mean": "CV F1", "test_accuracy": "Accuracy",
            "test_precision": "Precision", "test_recall": "Recall", "test_f1": "F1",
            "test_roc_auc": "ROC-AUC"}
    st.dataframe(table[list(cols)].rename(columns=cols).round(3), hide_index=True,
                 width="stretch")

st.subheader("Charts")
charts = [("01_roc_curves.png", "ROC curves"), ("02_confusion_matrix.png", "Confusion matrix"),
          ("03_feature_weights.png", "What drives the prediction")]
c1, c2 = st.columns(2)
for i, (file, caption) in enumerate(charts):
    path = paths["figures_dir"] / file
    if path.exists():
        (c1 if i % 2 == 0 else c2).image(str(path), caption=caption, width="stretch")

st.subheader("Features the model uses")
f = meta["features"]
text_cols = f["text"] if isinstance(f["text"], list) else [f["text"]]
st.markdown(f"- **Numbers:** {', '.join(f['numeric'])}\n"
            f"- **Categories:** {', '.join(f['categorical'])}\n"
            f"- **Text:** words in {', '.join(f'`{c}`' for c in text_cols)}")

st.subheader("Limits")
st.markdown(
    f"- About {round((1 - meta['test_scores']['accuracy']) * 10)} in 10 predictions are "
    "wrong - a screening aid, not a final decision.\n"
    "- The model learns from reviews, so it suits products that already have reviews.\n"
    "- Trained on 1,348 products from amazon.in; other shops or countries may differ.\n"
    f"- Saved {meta['saved_at']} with scikit-learn {meta['scikit_learn']}, "
    f"Python {meta['python']}."
)
