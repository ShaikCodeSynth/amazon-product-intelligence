"""Shared setup for every app page: project path, config, cached service.

Streamlit runs each page as a script, so this file makes the project's
src/ package importable and loads the model only once per session.
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st  # noqa: E402

from src.deployment.config import load_config  # noqa: E402
from src.deployment.service import PredictionService  # noqa: E402


@st.cache_resource(show_spinner="Loading the model...")
def get_service() -> PredictionService:
    cfg = get_config()
    p = cfg["paths"]
    return PredictionService(p["models_dir"], p["modeling_config"], cfg["input_limits"],
                             cfg["decision_threshold"])


@st.cache_data
def get_config() -> dict:
    return load_config()


def page_setup(title: str) -> dict:
    """Same browser-tab title, icon and layout on every page."""
    cfg = get_config()
    st.set_page_config(page_title=f"{title} | {cfg['app']['title']}",
                       page_icon=cfg["app"]["icon"], layout=cfg["app"]["layout"])
    return cfg


def load_service_or_stop() -> PredictionService:
    """The service, or a friendly message if no model has been trained yet."""
    try:
        return get_service()
    except FileNotFoundError:
        st.error("No trained model found. Train it first from the project folder:\n\n"
                 "`python -m src.modeling.main`")
        st.stop()
