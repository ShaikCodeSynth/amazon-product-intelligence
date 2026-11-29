"""The target: 1 = highly rated product (rating >= threshold), 0 = not."""

import pandas as pd


def make_target(df: pd.DataFrame, source: str, threshold: float, name: str) -> pd.Series:
    if df[source].isna().any():
        raise ValueError(f"{source} has missing values; clean the data first")
    return (df[source] >= threshold).astype(int).rename(name)


def class_balance(y: pd.Series) -> str:
    """'High: 520 (38.6%) | Not high: 828 (61.4%)'."""
    high = int(y.sum())
    total = len(y)
    return f"High: {high:,} ({high / total:.1%}) | Not high: {total - high:,} " \
           f"({(total - high) / total:.1%})"
