"""Load the clean product table produced by the cleaning stage."""

from pathlib import Path

import pandas as pd


def load_products(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found - run the cleaning pipeline first: "
                                f"python -m src.cleaning.main")
    return pd.read_parquet(path)
