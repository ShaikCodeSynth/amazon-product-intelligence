"""Load config/modeling_config.yaml and turn relative paths into full paths."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_DIR / "config" / "modeling_config.yaml"
REQUIRED_SECTIONS = ("paths", "target", "features", "split", "cross_validation",
                     "models", "selection_metric", "explain", "charts")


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
    return cfg
