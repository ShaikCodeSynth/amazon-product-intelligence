"""Load config/deployment_config.yaml and turn relative paths into full paths."""

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_DIR / "config" / "deployment_config.yaml"
LOG_ENV = "AMAZON_APP_PREDICTION_LOG"  # optional override of paths.prediction_log
DEMO_ENV = "AMAZON_APP_PUBLIC_DEMO"  # "true" -> public demo (see deployment_config.yaml)


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section in (
        "app",
        "paths",
        "input_limits",
        "batch",
        "decision_threshold",
        "default_mode",
        "monitoring",
    ):
        if section not in cfg:
            raise ValueError(f"Config {path.name} is missing section: {section}")
    cfg["paths"] = {k: PROJECT_DIR / v for k, v in cfg["paths"].items()}
    # Tests (or a second app copy) can log to another file without touching the config
    if os.environ.get(LOG_ENV):
        cfg["paths"]["prediction_log"] = Path(os.environ[LOG_ENV])
    cfg["public_demo"] = bool(cfg.get("public_demo", False))
    if os.environ.get(DEMO_ENV):
        cfg["public_demo"] = os.environ[DEMO_ENV].strip().lower() in ("1", "true", "yes")
    return cfg
