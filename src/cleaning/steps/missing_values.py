"""Step: handle missing values.

Each column in the config gets one strategy:
    quarantine -> move rows with a missing value to data/quarantine/
    median     -> fill with the column median
    zero       -> fill with 0
"""

import pandas as pd

from . import StepResult

STRATEGIES = ("quarantine", "median", "zero")


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    strategy = cfg["missing_values"]["strategy"]
    out = df.copy()
    details = {"Missing before": f"{int(out.isna().sum().sum()):,} cells"}
    quarantine_mask = pd.Series(False, index=out.index)
    reasons = pd.Series("", index=out.index, dtype="object")

    for col, how in strategy.items():
        if how not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{how}' for {col}. Use one of {STRATEGIES}")
        missing = out[col].isna()
        n = int(missing.sum())

        if n == 0:
            details[col] = "0 missing"
        elif how == "quarantine":
            quarantine_mask |= missing
            reasons[missing] = reasons[missing] + f"missing {col}; "
            details[col] = f"{n} missing -> quarantined"
        elif how == "median":
            value = out[col].median()
            out[col] = out[col].fillna(value)
            details[col] = f"{n} missing -> filled with median ({value})"
        elif how == "zero":
            out[col] = out[col].fillna(0)
            details[col] = f"{n} missing -> filled with 0"

    quarantined = out[quarantine_mask].copy()
    quarantined["quarantine_reason"] = reasons[quarantine_mask].str.rstrip("; ")
    out = out[~quarantine_mask].reset_index(drop=True)

    details["Rows quarantined"] = f"{len(quarantined):,}"
    details["Missing after"] = f"{int(out[list(strategy)].isna().sum().sum()):,} cells " \
                               f"(in handled columns)"
    return StepResult(out, details, quarantined if len(quarantined) else None)
