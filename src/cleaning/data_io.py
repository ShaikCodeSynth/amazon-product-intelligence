"""Read and write data files."""

from pathlib import Path

import pandas as pd


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV with every column as text (same as the understanding step).
    Nothing is converted on load, so every change is made - and logged - by a step."""
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as Parquet (keeps the column types)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as CSV (easy to open in Excel for review)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / 1024**2
