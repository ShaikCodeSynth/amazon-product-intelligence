"""Predict many products from a CSV file (columns follow the chosen model mode)."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find app/common.py

from common import get_modes, load_service_or_stop, mode_picker, page_setup  # noqa: E402

from src.deployment.schema import InputError  # noqa: E402

cfg = page_setup("Batch Predict")
mode = mode_picker()
service = load_service_or_stop(mode)
sample_file = cfg["paths"]["sample_file"]
max_rows = cfg["batch"]["max_rows"]

optional = [
    "product_id",
    "product_name",
    "discount_percentage",
    *[c for c in ("review_content", "about_product") if service.uses(c)],
]
st.title("Predict many products")
st.caption(
    f"Model: **{get_modes()[mode]}** · version `{service.version}` · threshold "
    f"{service.threshold:.2f}. Change the model in the sidebar."
)
st.markdown(
    f"Upload a CSV file with one product per row (up to {max_rows:,} rows). "
    f"Required columns: {', '.join(f'`{c}`' for c in service.required)}. "
    f"Optional: {', '.join(f'`{c}`' for c in optional)}. Other columns are ignored."
    + (" Separate several review titles with commas." if service.uses("review_title") else "")
)

c1, c2 = st.columns([3, 1])
uploaded = c1.file_uploader("CSV file", type=["csv"])
use_sample = c2.button(
    "Use the sample file", help=f"{sample_file.name}: 20 products + 2 broken rows to show the checks"
)
if sample_file.exists():
    c2.download_button(
        "Download sample", sample_file.read_bytes(), file_name=sample_file.name, mime="text/csv"
    )

if use_sample:
    st.session_state["batch_source"] = "sample"
if uploaded is not None:
    st.session_state["batch_source"] = "upload"

source = st.session_state.get("batch_source")
if source is None:
    st.stop()

try:
    if source == "upload" and uploaded is not None:
        frame = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
        name = uploaded.name
    else:
        frame = pd.read_csv(sample_file, dtype=str, keep_default_na=False)
        name = sample_file.name
    predictions, problems = service.predict_frame(frame, max_rows)
except (InputError, ValueError, pd.errors.ParserError) as err:
    st.error(f"This file cannot be used: {err}")
    st.stop()

st.divider()
st.subheader(f"Results for {name}")
high = int((predictions["prediction"] == "High rating").sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows in file", f"{len(frame):,}")
c2.metric("Predicted", f"{len(predictions):,}")
c3.metric("High rating", f"{high:,}")
c4.metric("Rows with problems", f"{problems['row'].nunique():,}")

if len(problems):
    with st.expander(f"⚠️ {problems['row'].nunique()} row(s) skipped - see why", expanded=True):
        st.dataframe(problems, hide_index=True, width="stretch")

if len(predictions):
    st.dataframe(
        predictions,
        hide_index=True,
        width="stretch",
        column_config={
            "prob_high_rating": st.column_config.NumberColumn(
                "Chance of high rating", format="%.3f", help="0 = surely not high, 1 = surely high"
            )
        },
    )
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download predictions (CSV)",
        predictions.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"predictions_{service.version}.csv",
        mime="text/csv",
        type="primary",
        help="Includes model_version, threshold and request_id, so every answer can be traced later.",
    )
    if len(problems):
        c2.download_button(
            "Download skipped rows (CSV)",
            problems.to_csv(index=False).encode("utf-8-sig"),
            file_name="skipped_rows.csv",
            mime="text/csv",
        )
    st.caption(f"Logged for monitoring as request `{predictions['request_id'].iloc[0]}`.")
