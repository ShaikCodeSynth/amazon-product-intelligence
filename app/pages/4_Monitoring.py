"""Monitoring: what the live model has been asked, and whether inputs still match training."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find app/common.py

from common import (  # noqa: E402
    NAVY,
    ORANGE,
    PINK,
    STATUS_ICON,
    TEAL,
    badge,
    get_modes,
    html,
    load_service_or_stop,
    mode_picker,
    page_setup,
)

from src.monitoring.health import PLAYBOOK, daily_volume, mode_health  # noqa: E402
from src.monitoring.prediction_log import read_log  # noqa: E402

cfg = page_setup("Monitoring")
mode = mode_picker()
service = load_service_or_stop(mode)
mon = cfg["monitoring"]
db = cfg["paths"]["prediction_log"]

st.title(f"Monitoring - {get_modes()[mode]}")
st.caption(
    f"Live version `{service.version}` · log `monitoring/predictions.db` · limits: "
    f"PSI ≥ {mon['psi_watch']} WATCH, ≥ {mon['psi_act']} ACT, at least "
    f"{mon['min_rows']} predictions to judge."
)

log = read_log(db, mode=mode)
if log.empty:
    st.info(
        "No predictions logged yet for this model. Use the Predict pages, or send "
        "simulated traffic from the project folder:\n\n`python -m src.monitoring.replay`"
    )
    st.stop()

health = mode_health(db, mode, service.version, service.reference, mon)
live = log[log["model_version"] == service.version]
c1, c2, c3, c4 = st.columns([3, 2, 2, 2])  # wide enough for "INSUFFICIENT"
c1.metric("Health", f"{STATUS_ICON[health['status']]} {health['status']}")
c2.metric("Predictions (live version)", f"{len(live):,}")
c3.metric("Called 'high'", f"{(live['prediction'] == 'High rating').mean():.0%}" if len(live) else "-")
c4.metric(
    "Median latency",
    f"{live['latency_ms'].median():.0f} ms" if len(live) else "-",
    help="Time to check and predict one request (a form submit or a whole CSV).",
)
html(f"<b>Status:</b> {badge(health['status'])} &nbsp;<b>What to do:</b> {health['message']}")
if (log["source"] == "replay").any():
    st.caption(
        "Includes simulated traffic (source 'replay', from `python -m "
        "src.monitoring.replay`). Real predictions have source 'form' or 'batch'."
    )

st.subheader("Predictions per day")
volume = daily_volume(db, mode)
per_day = volume.pivot_table(index="day", columns="source", values="predictions", aggfunc="sum", fill_value=0)
source_colour = {"form": ORANGE, "batch": TEAL, "replay": PINK}
st.bar_chart(per_day, height=260, color=[source_colour.get(c, NAVY) for c in per_day.columns])

st.subheader("Input drift against the training data")
if health["drift"] is None:
    st.write(PLAYBOOK["INSUFFICIENT"])
else:
    st.dataframe(
        health["drift"].assign(status=lambda t: t["status"].map(lambda s: f"{STATUS_ICON[s]} {s}")),
        hide_index=True,
        height=36 * (len(health["drift"]) + 1) + 3,  # show every row, no scrolling
        width="stretch",
        column_config={
            "psi": st.column_config.ProgressColumn(
                "PSI",
                min_value=0.0,
                max_value=max(0.5, float(health["drift"]["psi"].max())),
                format="%.3f",
                help="Population stability index vs the training products",
            ),
            "training_median": st.column_config.NumberColumn("Training median", format="%.1f"),
            "live_median": st.column_config.NumberColumn("Live median", format="%.1f"),
        },
    )
    st.caption(
        "Numbers: compared in 10 bins from the training data. Categories: the 30 most "
        "common training values + other. Text: number of words. '(model score)': the "
        "predicted probabilities vs those on the test products."
    )

with st.expander("Latest 50 predictions"):
    cols = [
        "logged_at",
        "source",
        "model_version",
        "product_id",
        "prob_high_rating",
        "prediction",
        "request_id",
    ]
    st.dataframe(log[cols].tail(50).iloc[::-1], hide_index=True, width="stretch")
