"""Numeric features: prices, discount, popularity, review count.

Prices and rating counts are very skewed (a few huge values), so they are
log-transformed: log(1 + x). Scaling to mean 0 / std 1 is learned later,
on the training rows only.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def add_numeric(df: pd.DataFrame, columns: list[str], log_columns: list[str]) -> pd.DataFrame:
    """Return the numeric feature columns; log columns are renamed log_<name>."""
    out = pd.DataFrame(index=df.index)
    for col in columns:
        values = df[col].astype("float64")
        if col in log_columns:
            out[f"log_{col}"] = np.log1p(values.clip(lower=0))
        else:
            out[col] = values
    return out


def numeric_transformer() -> StandardScaler:
    return StandardScaler()
