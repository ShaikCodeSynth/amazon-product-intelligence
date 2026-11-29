"""Step: outlier flags.

Outliers (very expensive or very popular products) are real data, so they
are kept. This step only adds a True/False column per number column:

    is_actual_price_outlier = True  when the value is outside
    Q1 - k × IQR  ...  Q3 + k × IQR      (IQR = Q3 - Q1, k = 1.5)

Analysis can then include or exclude outliers with one filter.
"""

import pandas as pd

from . import StepResult


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Lower and upper outlier limits with the IQR method."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    rule = cfg["outlier_flags"]
    if rule.get("method", "iqr") != "iqr":
        raise ValueError(f"Unknown outlier method: {rule['method']} (only 'iqr')")
    k = rule.get("iqr_multiplier", 1.5)
    out = df.copy()
    details = {"Method": f"IQR (k = {k}), rows are kept"}
    any_flag = pd.Series(False, index=out.index)

    for col in rule["columns"]:
        values = out[col].astype("float64")
        low, high = iqr_bounds(values.dropna(), k)
        flag = ((values < low) | (values > high)).fillna(False)
        out[f"is_{col}_outlier"] = flag.astype(bool)
        any_flag |= flag
        details[col] = f"{int(flag.sum()):,} flagged ({flag.mean():.1%}) | " \
                       f"limits {low:,.2f} to {high:,.2f}"

    details["Rows with any flag"] = f"{int(any_flag.sum()):,} ({any_flag.mean():.1%})"
    details["Columns added"] = f"{len(rule['columns'])} (is_<column>_outlier)"
    return StepResult(out, details)
