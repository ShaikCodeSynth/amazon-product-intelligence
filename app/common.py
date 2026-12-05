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

# ---- Look: "Amazon sunrise" ----------------------------------------------------
ORANGE, PINK, NAVY, TEAL = "#ff9900", "#ff4f6d", "#232f3e", "#00a8a8"
GREEN, AMBER, RED, GREY = "#18a558", "#f59e0b", "#e5484d", "#8a94a6"
STATUS_COLOR = {"OK": GREEN, "WATCH": AMBER, "ACT": RED, "INSUFFICIENT": GREY}

STYLE = f"""
<style>
[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #fff4e8 0%, #ffe9ef 100%);
}}
h1, h2, h3 {{ color: {NAVY}; }}
[data-testid="stMetric"] {{
  background: #ffffff; border-radius: 14px; padding: 14px 18px;
  border-left: 6px solid {ORANGE}; box-shadow: 0 2px 10px rgba(35, 47, 62, 0.08);
}}
[data-testid="stMetricValue"] {{ color: {NAVY}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius: 16px; box-shadow: 0 4px 18px rgba(35, 47, 62, 0.06);
}}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"],
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
  background: linear-gradient(90deg, {ORANGE}, {PINK}); border: none; color: white;
  font-weight: 600; border-radius: 10px;
}}
.hero {{
  background: linear-gradient(120deg, {ORANGE} 0%, #ff6f3c 45%, {PINK} 100%);
  border-radius: 22px; padding: 34px 38px; color: white; margin-bottom: 18px;
  box-shadow: 0 10px 30px rgba(255, 79, 109, 0.25);
}}
.hero h1 {{ color: white; margin: 0; font-size: 2.6rem; line-height: 1.15; }}
.hero p {{ color: rgba(255, 255, 255, 0.95); font-size: 1.15rem; margin: 10px 0 0 0; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px;
  margin: 6px 0 22px 0; }}
.tile {{ border-radius: 16px; padding: 16px 20px; color: white;
  box-shadow: 0 4px 14px rgba(35, 47, 62, 0.12); }}
.tile .v {{ font-size: 2rem; font-weight: 700; line-height: 1.1; }}
.tile .l {{ font-size: 0.9rem; opacity: 0.95; }}
.steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px;
  margin: 4px 0 20px 0; }}
.step {{ background: #fff8f1; border: 1px solid #ffe0c2; border-radius: 16px; padding: 16px 18px; }}
.step b {{ color: {NAVY}; }}
.step .n {{ display: inline-block; width: 28px; height: 28px; border-radius: 50%; color: white;
  background: linear-gradient(135deg, {ORANGE}, {PINK}); text-align: center; line-height: 28px;
  font-weight: 700; margin-right: 8px; }}
.badge {{ display: inline-block; padding: 3px 12px; border-radius: 999px; color: white;
  font-weight: 700; font-size: 0.85rem; letter-spacing: 0.02em; }}
.result {{ border-radius: 20px; padding: 24px 28px; color: white; margin: 8px 0 14px 0;
  box-shadow: 0 8px 26px rgba(35, 47, 62, 0.15); }}
.result .big {{ font-size: 2.2rem; font-weight: 800; line-height: 1.1; }}
.result .sub {{ font-size: 1.05rem; opacity: 0.95; margin-top: 6px; }}
.bars {{ margin: 6px 0 10px 0; }}
.bar {{ display: grid; grid-template-columns: minmax(180px, 2fr) 3fr; gap: 12px; align-items: center;
  padding: 5px 0; border-bottom: 1px solid #f1f1f1; font-size: 0.93rem; }}
.bar .track {{ background: #f3f4f6; border-radius: 999px; height: 12px; overflow: hidden; }}
.bar .fill {{ height: 12px; border-radius: 999px; }}
</style>
"""


def inject_style() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    html(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>')


def tiles(items: list[tuple[str, str, str]]) -> None:
    """Coloured number tiles: [(value, label, colour), ...]."""
    cells = "".join(
        f'<div class="tile" style="background:{c}"><div class="v">{v}</div><div class="l">{label}</div></div>'
        for v, label, c in items
    )
    html(f'<div class="tiles">{cells}</div>')


def badge(status: str) -> str:
    return (
        f'<span class="badge" style="background:{STATUS_COLOR.get(status, GREY)}">'
        f"{STATUS_ICON.get(status, '')} {status}</span>"
    )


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
    inject_style()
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
