"""Step: remove duplicates.

  1. removes exact duplicate rows
  2. keeps one row per key (product_id) - the copy with the highest
     'keep_by' value (rating_count), i.e. the most recent snapshot
The original row order is kept.
"""

import pandas as pd

from . import StepResult


def deduplicate(df: pd.DataFrame, key: str, keep_by: str | None = None) -> pd.DataFrame:
    """Keep one row per key; prefer the highest keep_by value (missing values last)."""
    ordered = df
    if keep_by:
        ordered = df.sort_values(keep_by, ascending=False, na_position="last",
                                 kind="stable")
    return ordered.drop_duplicates(subset=key, keep="first").sort_index()


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    rule = cfg["duplicates"]
    key, keep_by = rule["key"], rule.get("keep_by")

    rows_before = len(df)
    no_exact = df.drop_duplicates()
    exact_removed = rows_before - len(no_exact)

    dup_ids = int(no_exact[key].duplicated(keep=False).groupby(no_exact[key]).any().sum())
    out = deduplicate(no_exact, key, keep_by)
    key_removed = len(no_exact) - len(out)

    details = {
        "Exact duplicates": f"{exact_removed:,} rows removed",
        f"Duplicate {key}": f"{dup_ids:,} IDs | {key_removed:,} rows removed",
        "Kept copy": f"highest {keep_by}" if keep_by else "first",
        f"Unique {key}": f"{out[key].nunique():,}",
    }
    return StepResult(out.reset_index(drop=True), details)
