"""Step 8 - Outliers in the number columns (IQR method).

A value is an outlier when it is far from the middle 50% of the data:
    below Q1 - 1.5 × IQR   or   above Q3 + 1.5 × IQR     (IQR = Q3 - Q1)

Outliers are only reported here - not removed. Very expensive products
are real products, so they may be kept during cleaning.

Run from the project folder:
    python src/understanding/08_outliers.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import importlib
import time

from logger import blank_line, get_logger, kv

# Reuse helpers from earlier steps (file names start with a number,
# so they are imported with importlib)
load_data = importlib.import_module("01_load_data").load_data
step06 = importlib.import_module("06_summary_statistics")
NUMERIC_COLUMNS, to_number, fmt = step06.NUMERIC_COLUMNS, step06.to_number, step06.fmt

log = get_logger(__file__)


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 08: OUTLIERS STARTED")
    kv(log, "Method", "IQR (1.5 × IQR below Q1 / above Q3)")

    df = load_data()
    total_outlier_rows = set()
    flagged = []

    for col, (remove, pre, post) in NUMERIC_COLUMNS.items():
        s = to_number(df[col], remove).dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        below = s[s < low]
        above = s[s > high]
        count = len(below) + len(above)
        total_outlier_rows.update(below.index, above.index)

        # Only show a limit that real values can cross
        limits = []
        if low > s.min():
            limits.append(f"< {fmt(round(low, 2), pre, post)}: {len(below)}")
        if high < s.max():
            limits.append(f"> {fmt(round(high, 2), pre, post)}: {len(above)}")
        detail = f" | {', '.join(limits)}" if limits else ""

        kv(log, col, f"{count:,} outliers ({count / len(s):.1%}){detail}")
        if count:
            flagged.append(col)

    rows = len(df)
    n = len(total_outlier_rows)
    kv(log, "Rows with outliers", f"{n:,} of {rows:,} ({n / rows:.1%})")

    if flagged:
        log.warning(f"Outliers found in: {', '.join(flagged)}")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 08: OUTLIERS COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
