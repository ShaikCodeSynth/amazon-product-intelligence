"""Home page: what the app does, both live models side by side, health at a glance."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find app/common.py

from common import (  # noqa: E402
    STATUS_ICON,
    get_modes,
    get_registry,
    load_service_or_stop,
    mode_picker,
    page_setup,
    score_with_range,
)

from src.monitoring.health import mode_health  # noqa: E402

cfg = page_setup("Home")
chosen = mode_picker()
reg = get_registry()

st.title(f"{cfg['app']['icon']} {cfg['app']['title']}")
st.markdown(
    "Predicts whether an Amazon product will be **highly rated (rating ≥ 4.2)**. "
    "Two models answer two different questions. The one chosen in the sidebar is shown "
    "first and used on the other pages:"
)

modes = get_modes()
for mode in sorted(modes, key=lambda m: m != chosen):  # chosen model first
    label = modes[mode]
    if mode not in reg["live"]:
        st.warning(f"**{label}**: no live model - run `python -m src.modeling.main`.")
        continue
    service = load_service_or_stop(mode)
    meta = service.metadata
    health = mode_health(
        cfg["paths"]["prediction_log"], mode, service.version, service.reference, cfg["monitoring"]
    )
    with st.container(border=True):
        selected = " · ✅ selected" if mode == chosen else ""
        st.subheader(f"{label} · `{service.version}`{selected}", anchor=False)
        uses = ", ".join(meta["inputs"])
        st.caption(f"Uses: {uses}")
        c1, c2, c3 = st.columns(3)
        f1, f1_range = score_with_range(meta, "f1")
        c1.metric(
            "F1 (test)",
            f1,
            help=f1_range + f". Cross-validated F1: {meta['cv_f1_mean']:.2f}"
            f" ± {meta['cv_f1_std']:.2f}. Baseline (always 'not high'): 0.00.",
        )
        auc, auc_range = score_with_range(meta, "roc_auc")
        c2.metric("ROC-AUC (test)", auc, help=auc_range + ". 0.5 = guessing, 1.0 = perfect.")
        c3.metric(
            "Threshold",
            f"{service.threshold:.2f}",
            help="Chosen at training from the cost of each kind of mistake.",
        )
        st.markdown(f"**Health: {STATUS_ICON[health['status']]} {health['status']}** - {health['message']}")
        st.caption(
            f"{f1_range} (F1) · {auc_range} (ROC-AUC) · "
            f"{meta['trained_on_rows']:,} products · {health['rows']:,} predictions logged"
        )

st.subheader("Pages")
st.markdown(
    "- **Predict Product** - one product, with the features that pushed the prediction.\n"
    "- **Batch Predict** - a CSV of products; download predictions with an audit trail.\n"
    "- **Model Info** - scores with ranges, threshold, charts and limits.\n"
    "- **Monitoring** - prediction volume and input drift against the training data.\n"
    "- **Model Registry** - versions, release-gate decisions, rollback."
)
st.info(
    "A screening aid, not a final decision. Use **New listing** for products without "
    "reviews; **Existing product** only when reviews are available."
)
