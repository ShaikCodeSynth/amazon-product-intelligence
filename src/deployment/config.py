"""Load config/deployment_config.yaml and turn relative paths into full paths."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_DIR / "config" / "deployment_config.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section in ("app", "paths", "input_limits", "batch", "decision_threshold"):
        if section not in cfg:
            raise ValueError(f"Config {path.name} is missing section: {section}")
    cfg["paths"] = {k: PROJECT_DIR / v for k, v in cfg["paths"].items()}
    return cfg
