"""Step: review text.

  - removes image links (https://...) that were pasted inside reviews
  - tidies the commas left behind ('good,,nice' -> 'good,nice')
  - adds a column with the number of reviews included per product
"""

import pandas as pd

from . import StepResult

URL_PATTERN = r"https?://\S+?(?=,|\s|$)"


def remove_urls(series: pd.Series) -> pd.Series:
    """Remove URLs and the empty list items they leave behind."""
    cleaned = series.str.replace(URL_PATTERN, "", regex=True)
    cleaned = cleaned.str.replace(r"(,\s*){2,}", ",", regex=True)   # ',,' -> ','
    cleaned = cleaned.str.strip(", ").str.replace(r"\s+", " ", regex=True)
    return cleaned.mask(cleaned == "")


def count_items(series: pd.Series, separator: str = ",") -> pd.Series:
    """Number of comma-separated items per cell (missing -> 0)."""
    return (series.str.count(separator) + 1).fillna(0).astype("Int64")


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    rule = cfg["review_text"]
    out = df.copy()
    details = {}

    if rule.get("remove_urls", True):
        for col in rule["columns"]:
            has_url = out[col].str.contains(URL_PATTERN, regex=True, na=False)
            out[col] = remove_urls(out[col])
            details[col] = f"{int(has_url.sum()):,} rows had URLs -> removed"

    count_col = rule["count_column"]
    counts = count_items(out[rule["count_from"]])
    insert_at = out.columns.get_loc(rule["count_from"])
    out.insert(insert_at, count_col, counts)

    details[count_col] = f"min {counts.min()} | max {counts.max()} | " \
                         f"total {int(counts.sum()):,} reviews"
    details["Columns added"] = count_col
    return StepResult(out, details)
