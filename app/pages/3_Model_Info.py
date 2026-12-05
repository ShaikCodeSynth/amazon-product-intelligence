"""Model information (model card) of the live version of the chosen mode."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find app/common.py

from common import get_modes, load_service_or_stop, mode_picker, page_setup  # noqa: E402

cfg = page_setup("Model Info")
mode = mode_picker()
service = load_service_or_stop(mode)
meta = service.metadata
folder = cfg["paths"]["reports_dir"] / mode
LABELS = {
    "baseline": "Baseline",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
}
NAMES = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "balanced_accuracy": "Balanced accuracy",
}

st.title(f"Model card - {get_modes()[mode]}")
st.markdown(
    f"**Version** `{service.version}` · **model** "
    f"{LABELS.get(meta['model'], meta['model'])} · **goal** `{meta['goal']}` · "
    f"**trained** {service.entry['registered']} on {meta['trained_on_rows']:,} products"
)

st.subheader("Scores on unseen products, with their uncertainty")
ranges = meta.get("test_ranges", {})
table = pd.DataFrame(
    [
        {"Score": NAMES.get(k, k), "Value": v["value"], "95% range": f"{v['low']:.3f} - {v['high']:.3f}"}
        for k, v in ranges.items()
    ]
)
c1, c2 = st.columns([3, 2])
c1.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={"Value": st.column_config.NumberColumn(format="%.3f")},
)
c2.markdown(
    f"- Test set: **{meta['test_rows']} products** the model never saw; the range comes "
    "from resampling them 1,000 times.\n"
    f"- Cross-validated F1 on the training data: **{meta['cv_f1_mean']:.3f} ± "
    f"{meta['cv_f1_std']:.3f}** - the steadier estimate.\n"
    f"- Baseline (always 'not high'): F1 {meta['baseline_test_f1']:.2f}."
)

st.subheader("Decision threshold")
d = meta["decision"]
st.markdown(
    f"A product is called **high rating** when its probability is at least "
    f"**{d['threshold']:.2f}**. This is the threshold with the lowest cost of mistakes on "
    f"out-of-fold training predictions, with a false positive costing "
    f"{d['cost_false_positive']:g} and a false negative {d['cost_false_negative']:g} "
    "(`config/modeling_config.yaml`, section `decision`). Change the costs and retrain to "
    "move it."
)

comparison = folder / "metrics" / "model_comparison.csv"
if comparison.exists():
    st.subheader("Models compared (threshold 0.5)")
    t = pd.read_csv(comparison)
    t["model"] = t["model"].map(LABELS).fillna(t["model"])
    cols = {
        "model": "Model",
        "cv_f1_mean": "CV F1",
        "test_accuracy": "Accuracy",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1",
        "test_roc_auc": "ROC-AUC",
    }
    st.dataframe(t[list(cols)].rename(columns=cols).round(3), hide_index=True, width="stretch")

st.subheader("Charts")
charts = [
    ("01_roc_curves.png", "ROC curves"),
    ("02_confusion_matrix.png", "Confusion matrix"),
    ("03_feature_weights.png", "What drives the prediction"),
    ("05_threshold_costs.png", "Choosing the threshold"),
]
c1, c2 = st.columns(2)
shown = 0
for file, caption in charts:
    path = folder / "figures" / file
    if path.exists():
        (c1 if shown % 2 == 0 else c2).image(str(path), caption=caption, width="stretch")
        shown += 1
if shown == 0:
    st.caption("No charts yet - they are written by `python -m src.modeling.main`.")

st.subheader("Inputs")
st.markdown(f"Uses: {', '.join(f'`{c}`' for c in meta['inputs'])}.")

st.subheader("Limits")
st.markdown(
    (
        "- Reads review titles, texts and rating counts, which only exist after customers "
        "bought and rated the product - **not valid for brand-new listings** (use the New "
        "listing model).\n"
        if service.uses("review_title")
        else "- Uses only what is known before the first review, so it is weaker than the "
        "existing-product model but valid for new listings.\n"
    )
    + "- 1,348 products from amazon.in (one snapshot); other shops, countries or later "
    "years may differ - watch the Monitoring page.\n"
    "- A screening aid, not a final decision.\n"
    f"- Built with scikit-learn {meta['scikit_learn']}, pandas {meta['pandas']}, "
    f"Python {meta['python']}. File SHA-256 `{service.entry['sha256'][:16]}...`."
)
