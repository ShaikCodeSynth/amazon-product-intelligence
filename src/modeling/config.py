"""Load config/modeling_config.yaml and turn relative paths into full paths.

for_mode(cfg, mode) returns the config of one model mode: the features the
mode drops are removed and every output path gets the mode's own folder.
"""

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_DIR / "config" / "modeling_config.yaml"
REQUIRED_SECTIONS = (
    "paths",
    "target",
    "features",
    "split",
    "cross_validation",
    "models",
    "selection_metric",
    "explain",
    "charts",
)
DEFAULT_MODE = "reviewed"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"Config {path.name} is missing sections: {', '.join(missing)}")
    if cfg["target"]["source"] in cfg["features"]["numeric"]:
        raise ValueError("The target column cannot also be a feature")

    cfg["paths"] = {k: PROJECT_DIR / v for k, v in cfg["paths"].items()}
    cfg["config_file"] = path
    cfg.setdefault("modes", {DEFAULT_MODE: {"label": "All features", "drop": []}})
    return cfg


def modes(cfg: dict) -> list[str]:
    return list(cfg["modes"])


def for_mode(cfg: dict, mode: str) -> dict[str, Any]:
    """Config of one mode: dropped features removed, outputs in the mode's folders."""
    if mode not in cfg["modes"]:
        raise ValueError(f"Unknown mode '{mode}'. Available: {', '.join(cfg['modes'])}")
    out = copy.deepcopy(cfg)
    drop = set(cfg["modes"][mode].get("drop", []))
    f = out["features"]
    f["numeric"] = [c for c in f["numeric"] if c not in drop]
    f["log_transform"] = [c for c in f.get("log_transform", []) if c not in drop]
    f["categorical"] = [c for c in f["categorical"] if c not in drop]
    text = f["text"] if isinstance(f["text"], list) else [f["text"]]
    f["text"] = [s for s in text if s["column"] not in drop]
    if not (f["numeric"] or f["categorical"] or f["text"]):
        raise ValueError(f"Mode '{mode}' drops every feature")

    p = out["paths"]
    reports = p.get("reports_dir")
    if reports is not None:
        p["metrics_dir"] = reports / mode / "metrics"
        p["figures_dir"] = reports / mode / "figures"
        p["report_file"] = reports / mode / "model_report.md"
    if "features_dir" in p:
        p["features_file"] = p["features_dir"] / f"features_{mode}.parquet"
    out["mode"] = mode
    out["mode_label"] = cfg["modes"][mode].get("label", mode)
    return out


def model_inputs(mode_cfg: dict) -> list[str]:
    """Raw input columns a mode's model reads (before feature engineering)."""
    f = mode_cfg["features"]
    text = f["text"] if isinstance(f["text"], list) else [f["text"]]
    return [*f["numeric"], *f["categorical"], *(s["column"] for s in text)]
