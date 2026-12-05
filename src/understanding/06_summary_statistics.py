"""Step 6 - Summary statistics for the number columns.

The number columns are stored as text (see step 3). Here they are
converted to numbers in memory only - the raw file is not changed.
Values that cannot be converted (e.g. '|') are counted and skipped.

Also runs simple logic checks, e.g. discounted price above actual price.

Run from the project folder:
    python src/understanding/06_summary_statistics.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import importlib
import time

import pandas as pd
from logger import blank_line, get_logger, kv

# Reuse load_data() from step 1 (file name starts with a number,
# so it is imported with importlib)
load_data = importlib.import_module("01_load_data").load_data

log = get_logger(__file__)

# column -> (characters to remove, prefix/suffix shown in the log)
NUMERIC_COLUMNS = {
    "discounted_price": ("₹,", "₹", ""),
    "actual_price": ("₹,", "₹", ""),
    "discount_percentage": ("%", "", "%"),
    "rating": ("", "", ""),
    "rating_count": (",", "", ""),
}


def to_number(values: pd.Series, remove: str) -> pd.Series:
    """Strip symbols like ₹ , % and convert to numbers (bad values -> NaN)."""
    for ch in remove:
        values = values.str.replace(ch, "", regex=False)
    return pd.to_numeric(values.str.strip(), errors="coerce")


def fmt(value: float, pre: str, post: str) -> str:
    """Format a number: whole numbers without decimals, others with 2."""
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"
    return f"{pre}{text}{post}"


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 06: SUMMARY STATISTICS STARTED")

    df = load_data()
    nums = {}

    # ---- One line per number column ----------------------------------
    for col, (remove, pre, post) in NUMERIC_COLUMNS.items():
        s = to_number(df[col], remove)
        nums[col] = s
        v = s.dropna()
        skipped = len(s) - len(v)
        line = (
            f"min {fmt(v.min(), pre, post)} | max {fmt(v.max(), pre, post)} | "
            f"mean {fmt(round(v.mean(), 2), pre, post)} | "
            f"median {fmt(v.median(), pre, post)}"
        )
        if skipped:
            line += f" | {skipped} skipped"
        kv(log, col, line)

    # ---- Logic checks ------------------------------------------------
    disc, actual = nums["discounted_price"], nums["actual_price"]
    pct, rating = nums["discount_percentage"], nums["rating"]

    price_above = int((disc > actual).sum())
    rating_out = int(((rating < 1) | (rating > 5)).sum())
    expected_pct = ((1 - disc / actual) * 100).round()
    pct_mismatch = int(((expected_pct - pct).abs() > 1).sum())

    kv(log, "Disc > actual price", f"{price_above} rows")
    kv(log, "Rating outside 1-5", f"{rating_out} rows")
    kv(log, "Discount % mismatch", f"{pct_mismatch} rows (vs. price difference)")

    issues = price_above + rating_out + pct_mismatch
    if issues:
        log.warning(f"Logic check issues found: {issues} rows")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 06: SUMMARY STATISTICS COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
