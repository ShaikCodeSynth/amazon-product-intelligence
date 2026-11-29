"""Load the clean data produced by the cleaning stage."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class AnalysisData:
    products: pd.DataFrame      # one row per product (amazon_clean.parquet)
    reviews: pd.DataFrame       # one row per review  (amazon_reviews.parquet)


def load_data(cfg: dict) -> AnalysisData:
    paths = cfg["paths"]
    for key in ("products_file", "reviews_file"):
        if not paths[key].exists():
            raise FileNotFoundError(f"{paths[key].name} not found - run the cleaning "
                                    f"pipeline first: python -m src.cleaning.main")

    products = pd.read_parquet(paths["products_file"])
    reviews = pd.read_parquet(paths["reviews_file"])

    if cfg["settings"].get("exclude_outliers"):
        flags = [c for c in products.columns if c.startswith("is_") and c.endswith("_outlier")]
        keep = ~products[flags].any(axis=1)
        products = products[keep].reset_index(drop=True)
        reviews = reviews[reviews["product_id"].isin(products["product_id"])]

    return AnalysisData(products, reviews.reset_index(drop=True))


def add_bands(values: pd.Series, edges: list, labels: list[str]) -> pd.Series:
    """Put numbers into labelled bands; a null last edge means 'no upper limit'."""
    bins = [float("inf") if e is None else e for e in edges]
    return pd.cut(values, bins=bins, labels=labels, right=False, include_lowest=True)
