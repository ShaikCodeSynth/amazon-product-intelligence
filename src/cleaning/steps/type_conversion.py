"""Step: type conversion.

Turns number columns stored as text into real numbers:
    '₹1,099'   -> 1099.0   (currency)
    '64%'      -> 64.0     (percentage)
    '4.2'      -> 4.2      (decimal)
    '1,79,691' -> 179691   (integer, Indian comma grouping)

Values that still are not numbers after removing the symbols become
missing values and are counted as 'invalid'.
"""

import pandas as pd

from . import StepResult


def to_numeric(series: pd.Series, remove: list[str], dtype: str) -> pd.Series:
    """Remove symbols, convert to numbers, cast to dtype (bad values -> NA)."""
    cleaned = series.astype("string")
    for symbol in remove:
        cleaned = cleaned.str.replace(symbol, "", regex=False)
    numbers = pd.to_numeric(cleaned.str.strip(), errors="coerce")
    if dtype == "Int64":
        return numbers.round().astype("Int64")
    return numbers.astype(dtype)


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    out = df.copy()
    details = {}
    total_invalid = 0

    for group, rule in cfg["type_conversion"].items():
        for col in rule["columns"]:
            had_value = out[col].notna()
            out[col] = to_numeric(out[col], rule.get("remove", []), rule["dtype"])
            invalid = int((had_value & out[col].isna()).sum())
            total_invalid += invalid

            note = f" | {invalid} invalid -> NA" if invalid else ""
            details[col] = f"text -> {rule['dtype']} ({group}){note}"

    details["Invalid values"] = f"{total_invalid:,}"
    return StepResult(out, details)
