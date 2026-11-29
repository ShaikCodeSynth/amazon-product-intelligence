"""Step 7 - Unique values.

  - How many distinct values each column has
  - Main categories (first level of the 'category' column)
  - Most common ratings
  - Columns with only one value (useless for analysis)

Run from the project folder:
    python src/understanding/07_unique_values.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import importlib
import time

from logger import blank_line, get_logger, kv

# Reuse load_data() from step 1 (file name starts with a number,
# so it is imported with importlib)
load_data = importlib.import_module("01_load_data").load_data

log = get_logger(__file__)

TOP_N = 3


def top_values(series, n: int = TOP_N) -> str:
    """'A (10), B (7), C (5)' for the n most common values."""
    counts = series.value_counts().head(n)
    return ", ".join(f"{v} ({c:,})" for v, c in counts.items())


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 07: UNIQUE VALUES STARTED")

    df = load_data()
    rows = len(df)

    # ---- Distinct values per column ----------------------------------
    for col in df.columns:
        n = df[col].nunique()
        kv(log, col, f"{n:,} unique ({n / rows:.1%})")

    # ---- Category levels ---------------------------------------------
    levels = df["category"].str.split("|")
    main_cat = levels.str[0]
    kv(log, "Category depth", f"{levels.str.len().min()} to {levels.str.len().max()} levels")
    kv(log, "Main categories", f"{main_cat.nunique()}")
    kv(log, "Top main categories", top_values(main_cat))
    kv(log, "Top ratings", top_values(df["rating"]))

    # ---- Columns with a single value ---------------------------------
    constant = [c for c in df.columns if df[c].nunique() <= 1]
    kv(log, "Constant columns", len(constant) if not constant else ", ".join(constant))

    total_secs = time.perf_counter() - start
    log.info(f"STEP 07: UNIQUE VALUES COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
