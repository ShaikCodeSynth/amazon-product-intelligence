"""Step: text cleaning.

  - trims spaces at the start and end of every text cell
  - collapses repeated spaces and line breaks into one space
  - turns placeholder values ('', '|', 'NA', 'null', ...) into real missing values
"""

import pandas as pd

from . import StepResult


def clean_text(series: pd.Series, collapse_whitespace: bool = True) -> pd.Series:
    """Trim (and optionally collapse) whitespace in a text column."""
    cleaned = series.str.strip()
    if collapse_whitespace:
        cleaned = cleaned.str.replace(r"\s+", " ", regex=True)
    return cleaned


def replace_placeholders(series: pd.Series, placeholders: list[str]) -> pd.Series:
    """Turn placeholder text into missing values (case-insensitive)."""
    lookup = {p.lower() for p in placeholders}
    is_placeholder = series.str.lower().isin(lookup)
    return series.mask(is_placeholder)


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    rules = cfg["text_cleaning"]
    out = df.copy()
    text_cols = out.select_dtypes(include=["object", "string"]).columns

    changed_cells = 0
    placeholder_cells = 0
    placeholder_by_col = {}

    for col in text_cols:
        original = out[col]
        cleaned = clean_text(original, rules.get("collapse_whitespace", True))
        changed_cells += int((cleaned != original).sum())

        before_na = cleaned.isna().sum()
        cleaned = replace_placeholders(cleaned, rules["placeholders"])
        found = int(cleaned.isna().sum() - before_na)
        if found:
            placeholder_by_col[col] = found
        placeholder_cells += found
        out[col] = cleaned

    details = {
        "Text columns": len(text_cols),
        "Cells trimmed": f"{changed_cells:,}",
        "Placeholders -> NA": f"{placeholder_cells:,}",
    }
    for col, n in placeholder_by_col.items():
        details[f"  {col}"] = f"{n:,} placeholder(s)"
    return StepResult(out, details)
