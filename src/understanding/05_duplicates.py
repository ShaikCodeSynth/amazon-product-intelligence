"""Step 5 - Duplicates.

Checks three kinds of duplicates:
  - Exact rows        : every column is the same
  - Duplicate keys    : the same product_id appears more than once
  - Near duplicates   : same product_id, but some columns differ
                        (shows which columns differ)

Run from the project folder:
    python src/understanding/05_duplicates.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import importlib
import time

from logger import blank_line, get_logger, kv

# Reuse load_data() from step 1 (file name starts with a number,
# so it is imported with importlib)
load_data = importlib.import_module("01_load_data").load_data

log = get_logger(__file__)

KEY = "product_id"


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 05: DUPLICATES STARTED")

    df = load_data()
    rows = len(df)

    # ---- Exact duplicate rows ----------------------------------------
    exact = int(df.duplicated().sum())

    # ---- Duplicate product_id ----------------------------------------
    key_counts = df[KEY].value_counts()
    dup_keys = key_counts[key_counts > 1]
    extra_key_rows = int(df.duplicated(subset=KEY).sum())
    unique_keys = df[KEY].nunique()

    # ---- Same product_id but different values ------------------------
    dup_groups = df[df[KEY].isin(dup_keys.index)]
    differing = dup_groups.groupby(KEY).nunique().gt(1)
    near_keys = int(differing.any(axis=1).sum())
    cols_differ = differing.sum()
    cols_differ = cols_differ[cols_differ > 0].sort_values(ascending=False)

    kv(log, "Total rows", f"{rows:,}")
    kv(log, "Exact duplicates", f"{exact:,} rows")
    kv(log, f"Unique {KEY}", f"{unique_keys:,}")
    kv(log, f"Duplicate {KEY}", f"{len(dup_keys):,} IDs | {extra_key_rows:,} extra rows")
    kv(log, "Max repeats per ID", int(key_counts.max()))
    kv(log, "Same ID, diff values", f"{near_keys:,} IDs")
    if len(cols_differ):
        summary = ", ".join(f"{c} ({n})" for c, n in cols_differ.items())
        kv(log, "Columns that differ", summary)
    kv(log, "Rows after dedup", f"{unique_keys:,} (by {KEY})")

    if exact or extra_key_rows:
        log.warning(f"Duplicates found: {exact} exact rows, "
                    f"{extra_key_rows} repeated {KEY} rows")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 05: DUPLICATES COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
