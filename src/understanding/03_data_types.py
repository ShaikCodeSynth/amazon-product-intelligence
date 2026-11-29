"""Step 3 - Data types: what kind of values each column really holds.

Every column is loaded as text (string). This step looks at the actual
values and detects the real type, e.g. '₹1,099' is a currency stored as text.

Run from the project folder:
    python src/understanding/03_data_types.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import importlib
import re
import time

import pandas as pd

from logger import blank_line, get_logger, kv

# Reuse load_data() from step 1 (file name starts with a number,
# so it is imported with importlib)
load_data = importlib.import_module("01_load_data").load_data

log = get_logger(__file__)

# Value patterns, checked in this order. A column gets the first type
# that matches at least 90% of its non-empty values.
PATTERNS = [
    ("Currency (₹)", re.compile(r"^₹[\d,]+(\.\d+)?$")),
    ("Percentage (%)", re.compile(r"^\d+(\.\d+)?%$")),
    ("Integer", re.compile(r"^\d+$")),
    # commas in any grouping: 24,269 or Indian style 1,79,691
    ("Integer (with commas)", re.compile(r"^\d+(,\d+)*$")),
    ("Decimal", re.compile(r"^\d+(\.\d+)?$")),
    ("URL", re.compile(r"^https?://\S+$")),
    ("ID", re.compile(r"^[A-Z0-9]{8,}$")),
    # one or more IDs (a product with a single review has just one)
    ("ID list (comma-separated)", re.compile(r"^[A-Z0-9]{8,}(,[A-Z0-9]{8,})*$")),
]
MIN_MATCH = 0.90
NUMERIC_TYPES = {"Currency (₹)", "Percentage (%)", "Integer",
                 "Integer (with commas)", "Decimal"}


def detect_type(values: pd.Series) -> tuple[str, int, int]:
    """Return (detected type, empty count, invalid count) for one column."""
    empty = int((values.str.strip() == "").sum())
    filled = values[values.str.strip() != ""]
    if filled.empty:
        return "Empty", empty, 0

    for name, pattern in PATTERNS:
        matches = filled.str.match(pattern)
        if matches.mean() >= MIN_MATCH:
            return name, empty, int((~matches).sum())

    # No pattern fits -> free text
    if filled.str.contains("|", regex=False).mean() > 0.5:
        return "Text (pipe-separated)", empty, 0
    return "Text", empty, 0


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 03: DATA TYPES STARTED")

    df = load_data()
    kv(log, "Current dtype", f"string (all {df.shape[1]} columns)")

    numeric_as_text = 0
    columns_with_invalid = []

    for col in df.columns:
        dtype, empty, invalid = detect_type(df[col])
        notes = []
        if empty:
            notes.append(f"{empty} empty")
        if invalid:
            notes.append(f"{invalid} invalid")
            columns_with_invalid.append(col)
        extra = f" | {', '.join(notes)}" if notes else ""
        kv(log, col, f"{dtype}{extra}")

        if dtype in NUMERIC_TYPES:
            numeric_as_text += 1

    kv(log, "Numeric as text", f"{numeric_as_text} columns (need conversion)")
    if columns_with_invalid:
        log.warning(f"Invalid values found in: {', '.join(columns_with_invalid)}")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 03: DATA TYPES COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
