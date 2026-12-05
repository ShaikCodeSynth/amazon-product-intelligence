"""Model registry: every version, its release-gate decision, integrity, and rollback."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find app/common.py

from common import get_modes, get_registry, mode_picker, page_setup  # noqa: E402

from src.modeling import registry  # noqa: E402

cfg = page_setup("Model Registry")
mode_picker()
models_dir = cfg["paths"]["models_dir"]
reg = get_registry()
labels = get_modes()

st.title("Model registry")
st.caption(
    "`models/registry.json` decides which version the app uses. A new version goes "
    "live only if it passes the release gate; a file whose SHA-256 changed is refused."
)

if not reg["versions"]:
    st.info("No versions yet - train with `python -m src.modeling.main`.")
    st.stop()

rows = []
for v in reg["versions"]:
    m = v["metadata"]
    rows.append(
        {
            "version": v["version"],
            "model": labels.get(v["mode"], v["mode"]),
            "status": v["status"],
            "registered": v["registered"],
            "test F1": m["test_scores"]["f1"],
            "CV F1": m["cv_f1_mean"],
            "threshold": m["decision"]["threshold"],
            "file intact": "✅" if registry.verify(models_dir, v) else "❌ changed / missing",
            "release gate": v["gate"],
        }
    )
st.dataframe(
    pd.DataFrame(rows).iloc[::-1],
    hide_index=True,
    width="stretch",
    column_config={
        "test F1": st.column_config.NumberColumn(format="%.3f"),
        "CV F1": st.column_config.NumberColumn(format="%.3f"),
    },
)


def rollback_section() -> None:
    """Pick a mode, give a reason, confirm, roll back to the previous retired version."""
    c1, c2 = st.columns([2, 3])
    target_mode = c1.selectbox("Model", [m for m in labels if m in reg["live"]], format_func=labels.get)
    versions = registry.load_registry(models_dir)["versions"]
    current = reg["live"].get(target_mode)
    idx = next(i for i, v in enumerate(versions) if v["version"] == current)
    candidates = [v for v in versions[:idx] if v["mode"] == target_mode and v["status"] == "retired"]
    if not candidates:
        c2.info(f"`{current}` is live and there is no earlier retired version to go back to.")
        return
    c2.markdown(f"Live: `{current}` → roll back to `{candidates[-1]['version']}`")
    reason = c2.text_input(
        "Reason (kept in the audit trail)",
        placeholder="e.g. complaints about wrong predictions since the last release",
    )
    confirm = c2.checkbox("I understand the app will switch versions immediately")
    if c2.button("Roll back", type="primary", disabled=not (confirm and reason.strip())):
        done = registry.rollback(models_dir, target_mode, reason.strip())
        st.success(f"`{done['version']}` is live again.")
        st.rerun()


st.subheader("Roll back")
if cfg["public_demo"]:
    st.info(
        "Rollback is switched off on this public demo, so visitors cannot change the live "
        "model. Run the app locally to try it (see the README)."
    )
else:
    rollback_section()

st.subheader("Audit trail")
st.dataframe(pd.DataFrame(reg["events"]).iloc[::-1], hide_index=True, width="stretch")
