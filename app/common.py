"""Shared setup for every app page: project path, config, model mode, cached service.

Streamlit runs each page as a script, so this file makes the project's
src/ package importable. The service is cached per (mode, live version):
after a promotion or rollback the next page load uses the new version.
"""

import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import streamlit as st  # noqa: E402

from src.deployment.config import DEMO_ENV, load_config  # noqa: E402
from src.deployment.service import PredictionService  # noqa: E402
from src.modeling import registry  # noqa: E402
from src.modeling.config import load_config as load_modeling_config  # noqa: E402

STATUS_ICON = {"OK": "🟢", "WATCH": "🟠", "ACT": "🔴", "INSUFFICIENT": "⚪"}


@st.cache_data
def get_config() -> dict:
    cfg = load_config()
    if on_community_cloud(PROJECT_DIR) and not os.environ.get(DEMO_ENV):
        cfg["public_demo"] = True  # public link: no rollback, demo traffic
    return cfg


def on_community_cloud(project_dir: Path) -> bool:
    """Streamlit Community Cloud runs every app from /mount/src/<repository>."""
    return project_dir.as_posix().startswith("/mount/src/")


@st.cache_data
def get_modes() -> dict[str, str]:
    """{mode: label} from the modeling config."""
    m = load_modeling_config(get_config()["paths"]["modeling_config"])["modes"]
    return {k: v.get("label", k) for k, v in m.items()}


def get_registry() -> dict:
    return registry.load_registry(get_config()["paths"]["models_dir"])


@st.cache_resource(show_spinner="Loading the model...")
def _service(mode: str, live_version: str | None) -> PredictionService:
    cfg = get_config()
    p = cfg["paths"]
    return PredictionService(
        p["models_dir"],
        p["modeling_config"],
        cfg["input_limits"],
        mode,
        p["prediction_log"],
        cfg["decision_threshold"],
    )


@st.cache_resource(show_spinner="Preparing the demo data (first start only)...")
def _seed_demo_traffic() -> int:
    """Public demo: fill an empty prediction log once per app start."""
    from src.monitoring.replay import seed_if_empty

    return seed_if_empty(get_config())


def page_setup(title: str) -> dict:
    """Same browser-tab title, icon and layout on every page."""
    cfg = get_config()
    st.set_page_config(
        page_title=f"{title} | {cfg['app']['title']}",
        page_icon=cfg["app"]["icon"],
        layout=cfg["app"]["layout"],
    )
    if cfg["public_demo"]:
        _seed_demo_traffic()
    return cfg


def mode_picker() -> str:
    """Model mode chosen in the sidebar (kept while moving between pages)."""
    labels = get_modes()
    cfg = get_config()
    if st.session_state.get("mode") not in labels:
        st.session_state["mode"] = (
            cfg["default_mode"] if cfg["default_mode"] in labels else next(iter(labels))
        )
    # Widget state is reset when pages change, so the choice lives in its own key
    st.session_state["_mode_widget"] = st.session_state["mode"]
    st.sidebar.radio(
        "Model",
        list(labels),
        key="_mode_widget",
        format_func=labels.get,
        on_change=lambda: st.session_state.update(mode=st.session_state["_mode_widget"]),
        help="Existing product: uses reviews and rating counts. "
        "New listing: only what is known before the first review.",
    )
    return st.session_state["mode"]


def load_service_or_stop(mode: str) -> PredictionService:
    """The live service of a mode, or a clear message when it cannot be loaded."""
    try:
        return _service(mode, get_registry()["live"].get(mode))
    except FileNotFoundError:
        st.error(
            "No trained model found for this mode. Train it first from the project "
            "folder:\n\n`python -m src.modeling.main`"
        )
        st.stop()
    except registry.IntegrityError as err:
        st.error(f"The model file was refused: {err}")
        st.stop()


def score_with_range(meta: dict, key: str, pct: bool = False) -> tuple[str, str]:
    """('0.75', '95% range 0.68 - 0.81') from a version's metadata."""
    r = meta.get("test_ranges", {}).get(key)
    value = meta["test_scores"][key]
    fmt = (lambda v: f"{v:.0%}") if pct else (lambda v: f"{v:.2f}")
    return fmt(value), (f"95% range {fmt(r['low'])} - {fmt(r['high'])}" if r else "")
