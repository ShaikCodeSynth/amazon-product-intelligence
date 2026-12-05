"""Home page: what the app does, both live models side by side, health at a glance."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find app/common.py

from common import (  # noqa: E402
    NAVY,
    ORANGE,
    PINK,
    TEAL,
    badge,
    get_modes,
    get_registry,
    hero,
    html,
    load_service_or_stop,
    mode_picker,
    page_setup,
    score_with_range,
    tiles,
)

from src.monitoring.health import mode_health  # noqa: E402

cfg = page_setup("Home")
chosen = mode_picker()
reg = get_registry()

modes = get_modes()
hero(
    f"{cfg['app']['icon']} {cfg['app']['title']}",
    "Will this Amazon product be <b>highly rated (4.2★ or more)</b>? Two tested, versioned and "
    "monitored machine-learning models answer in under a second.",
)
if chosen in reg["live"]:
    m = load_service_or_stop(chosen).metadata
    logged = sum(
        mode_health(
            cfg["paths"]["prediction_log"], k, v, load_service_or_stop(k).reference, cfg["monitoring"]
        )["rows"]
        for k, v in reg["live"].items()
    )
    tiles(
        [
            (f"{m['trained_on_rows'] + m.get('test_rows', 0):,}", "Amazon products learned from", ORANGE),
            (f"{m['test_scores']['f1']:.2f}", f"F1 on unseen products · {modes[chosen]}", TEAL),
            (f"{m['test_scores']['roc_auc']:.2f}", "ROC-AUC (0.5 = guessing)", NAVY),
            (f"{logged:,}", "Predictions monitored", PINK),
        ]
    )

st.subheader("How it works", anchor=False)
html(
    '<div class="steps">'
    '<div class="step"><span class="n">1</span><b>Describe a product</b><br>'
    "Price, discount, category and - if it has them - its reviews. Or upload a CSV.</div>"
    '<div class="step"><span class="n">2</span><b>Get a prediction</b><br>'
    "The live model checks the input, predicts the chance of 4.2★+ and shows what pushed it.</div>"
    '<div class="step"><span class="n">3</span><b>Trust it</b><br>'
    "Every model is versioned and release-gated; every prediction is logged and watched for drift.</div>"
    "</div>"
)

st.subheader("The two models", anchor=False)
st.caption("The one chosen in the sidebar is shown first and used on the other pages.")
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
        html(f"<b>Health:</b> {badge(health['status'])} &nbsp;{health['message']}")
        st.caption(
            f"{f1_range} (F1) · {auc_range} (ROC-AUC) · "
            f"{meta['trained_on_rows']:,} products · {health['rows']:,} predictions logged"
        )

st.subheader("Pages", anchor=False)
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
