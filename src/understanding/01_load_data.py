"""Step 1 - Load the raw Amazon sales CSV.

Run from the project folder:
    python src/understanding/01_load_data.py

Output is shown in the terminal and saved to logs/understanding.log
"""

import time
from pathlib import Path

import pandas as pd

from logger import blank_line, get_logger, kv

# Path to the raw file (works no matter where you run the script from)
PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_FILE = PROJECT_DIR / "data" / "raw" / "amazon.csv"

log = get_logger(__file__)


def load_data(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the raw CSV with every column as text, so nothing is hidden
    by automatic type conversion (e.g. '₹1,099' stays exactly as written)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main() -> None:
    start = time.perf_counter()
    log.info("STEP 01: LOAD DATA STARTED")

    if not RAW_FILE.exists():
        log.error(f"Source file not found: {RAW_FILE}")
        log.error("STEP 01: LOAD DATA FAILED")
        raise SystemExit(1)

    kv(log, "Source file", RAW_FILE.name)
    kv(log, "Source directory", RAW_FILE.parent.relative_to(PROJECT_DIR).as_posix())
    kv(log, "File size", f"{RAW_FILE.stat().st_size / 1024**2:.2f} MB")

    load_start = time.perf_counter()
    df = load_data()
    load_secs = time.perf_counter() - load_start

    kv(log, "Dataset shape", f"{df.shape[0]:,} rows × {df.shape[1]:,} columns")
    kv(log, "Memory usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    kv(log, "Data type", "Raw (all columns loaded as string)")
    kv(log, "Load duration", f"{load_secs:.2f} sec")

    total_secs = time.perf_counter() - start
    log.info(f"STEP 01: LOAD DATA COMPLETED | Duration: {total_secs:.2f} sec")
    blank_line(log)


if __name__ == "__main__":
    main()
