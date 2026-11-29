"""Step 4 - Missing values.

Counts two kinds of missing data in every column:
  - Empty       : blank cells or cells with only spaces
  - Placeholder : text that means "no value", e.g. 'NA', 'null', '-', '|'

Run from the project folder:
    python src/understanding/04_missing_values.py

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

PLACEHOLDERS = {"na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "|"}


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 04: MISSING VALUES STARTED")

    df = load_data()
    cleaned = df.apply(lambda s: s.str.strip())

    is_empty = cleaned == ""
    is_placeholder = cleaned.apply(lambda s: s.str.lower().isin(PLACEHOLDERS))
    is_missing = is_empty | is_placeholder

    total_cells = df.size
    missing_cells = int(is_missing.sum().sum())
    rows_missing = int(is_missing.any(axis=1).sum())
    cols_missing = [c for c in df.columns if is_missing[c].any()]

    # ---- Summary -----------------------------------------------------
    kv(log, "Total cells", f"{total_cells:,}")
    kv(log, "Missing cells", f"{missing_cells:,} ({missing_cells / total_cells:.2%})")
    kv(log, "Empty cells", f"{int(is_empty.sum().sum()):,}")
    kv(log, "Placeholder cells", f"{int(is_placeholder.sum().sum()):,}")
    kv(log, "Rows with missing", f"{rows_missing:,} of {len(df):,}")
    kv(log, "Columns w/ missing", f"{len(cols_missing)} of {df.shape[1]}")

    # ---- Only the columns that have missing values -------------------
    for col in cols_missing:
        empty = int(is_empty[col].sum())
        found = df.loc[is_placeholder[col], col].str.strip().unique()
        parts = []
        if empty:
            parts.append(f"{empty} empty")
        if len(found):
            values = ", ".join(f"'{v}'" for v in found)
            parts.append(f"{int(is_placeholder[col].sum())} placeholder ({values})")
        pct = is_missing[col].mean()
        kv(log, col, f"{' + '.join(parts)} | {pct:.2%}")

    if missing_cells:
        log.warning(f"Missing values found in: {', '.join(cols_missing)}")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 04: MISSING VALUES COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
