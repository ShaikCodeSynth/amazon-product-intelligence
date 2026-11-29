"""Step 2 - Dataset shape and column names.

Run from the project folder:
    python src/understanding/02_shape_and_columns.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import importlib
import re
import time

from logger import blank_line, get_logger, kv

# Reuse load_data() from step 1 (file name starts with a number,
# so it is imported with importlib)
load_data = importlib.import_module("01_load_data").load_data

log = get_logger(__file__)

SNAKE_CASE = re.compile(r"^[a-z][a-z0-9_]*$")


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 02: SHAPE AND COLUMNS STARTED")

    df = load_data()
    rows, cols = df.shape

    # ---- Column name checks ------------------------------------------
    columns = list(df.columns)
    duplicates = sorted({c for c in columns if columns.count(c) > 1})
    blank = [c for c in columns if not str(c).strip() or str(c).startswith("Unnamed")]
    extra_spaces = [c for c in columns if c != c.strip()]
    not_snake = [c for c in columns if not SNAKE_CASE.match(c)]

    kv(log, "Dataset shape", f"{rows:,} rows × {cols:,} columns")
    kv(log, "Total cells", f"{rows * cols:,}")
    kv(log, "Duplicate columns", len(duplicates))
    kv(log, "Unnamed columns", len(blank))
    kv(log, "Extra spaces", len(extra_spaces))
    kv(log, "Naming format", f"snake_case ({cols - len(not_snake)}/{cols} columns)")

    issues = len(duplicates) + len(blank) + len(extra_spaces) + len(not_snake)
    if issues:
        log.warning(f"Column name issues found: {issues}")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 02: SHAPE AND COLUMNS COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
