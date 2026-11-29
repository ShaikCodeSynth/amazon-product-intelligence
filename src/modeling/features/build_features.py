"""Combine all features: the feature table and the learning preprocessor."""

import pandas as pd
from sklearn.compose import ColumnTransformer

from .category_features import category_transformer
from .numeric_features import add_numeric, numeric_transformer
from .target import make_target
from .text_features import clean_titles, text_transformer

TEXT_FEATURE = "review_text"


def build_features(products: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """X = one row per product with every input column (no rating needed).
    Used for training and for predicting new products in the app."""
    f = cfg["features"]
    numeric = add_numeric(products, f["numeric"], f.get("log_transform", []))
    return pd.concat([
        products[["product_id"]],
        numeric,
        products[f["categorical"]].astype("string").fillna("unknown"),
        clean_titles(products[f["text"]["column"]]).rename(TEXT_FEATURE),
    ], axis=1)


def build_feature_table(products: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """X (features) and y (the 0/1 target) for training."""
    t = cfg["target"]
    y = make_target(products, t["source"], t["threshold"], t["name"])
    return build_features(products, cfg), y


def numeric_columns(X: pd.DataFrame, cfg: dict) -> list[str]:
    f = cfg["features"]
    return [c for c in X.columns if c not in ("product_id", TEXT_FEATURE, *f["categorical"])]


def make_preprocessor(X: pd.DataFrame, cfg: dict) -> ColumnTransformer:
    """Learns scaling, category list and word list - fit on training rows only."""
    f = cfg["features"]
    return ColumnTransformer([
        ("num", numeric_transformer(), numeric_columns(X, cfg)),
        ("cat", category_transformer(f["min_category_count"]), f["categorical"]),
        ("txt", text_transformer(f["text"]), TEXT_FEATURE),      # a string -> 1-D text input
    ], remainder="drop", sparse_threshold=1.0)
