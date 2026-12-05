"""Load config/cleaning_config.yaml and turn relative paths into full paths."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_DIR / "config" / "cleaning_config.yaml"

REQUIRED_SECTIONS = (
    "paths",
    "pipeline",
    "text_cleaning",
    "type_conversion",
    "duplicates",
    "missing_values",
    "category_split",
    "review_text",
    "outlier_flags",
    "validation",
    "reviews_table",
)


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the YAML config, check required sections, resolve paths."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"Config {path.name} is missing sections: {', '.join(missing)}")

    cfg["paths"] = {k: PROJECT_DIR / v for k, v in cfg["paths"].items()}
    cfg["config_file"] = path
    return cfg
