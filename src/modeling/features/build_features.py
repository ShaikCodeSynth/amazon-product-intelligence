"""Combine all features: the feature table and the learning preprocessor."""

import pandas as pd
from sklearn.compose import ColumnTransformer

from .category_features import category_transformer
from .numeric_features import add_numeric, numeric_transformer
from .target import make_target
from .text_features import clean_titles, text_transformer


def text_specs(cfg: dict) -> list[dict]:
    """The text columns from the config (a list; a single entry is also accepted)."""
    text = cfg["features"]["text"]
    return text if isinstance(text, list) else [text]


def text_feature_name(column: str) -> str:
    """Name of the cleaned text column in the feature table, e.g. text_review_title."""
    return f"text_{column}"


def build_features(products: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """X = one row per product with every input column (no rating needed).
    Used for training and for predicting new products in the app.
    A missing text column is treated as empty text."""
    f = cfg["features"]
    numeric = add_numeric(products, f["numeric"], f.get("log_transform", []))
    texts = []
    for spec in text_specs(cfg):
        col = spec["column"]
        raw = products[col] if col in products.columns else pd.Series("", index=products.index)
        texts.append(clean_titles(raw).rename(text_feature_name(col)))
    return pd.concat(
        [
            products[["product_id"]],
            numeric,
            products[f["categorical"]].astype("string").fillna("unknown"),
            *texts,
        ],
        axis=1,
    )


def build_feature_table(products: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """X (features) and y (the 0/1 target) for training."""
    t = cfg["target"]
    y = make_target(products, t["source"], t["threshold"], t["name"])
    return build_features(products, cfg), y


def numeric_columns(X: pd.DataFrame, cfg: dict) -> list[str]:
    skip = {
        "product_id",
        *cfg["features"]["categorical"],
        *(text_feature_name(s["column"]) for s in text_specs(cfg)),
    }
    return [c for c in X.columns if c not in skip]


def make_preprocessor(X: pd.DataFrame, cfg: dict) -> ColumnTransformer:
    """Learns scaling, category list and word lists - fit on training rows only."""
    f = cfg["features"]
    parts = [
        ("num", numeric_transformer(), numeric_columns(X, cfg)),
        ("cat", category_transformer(f["min_category_count"]), f["categorical"]),
    ]
    for spec in text_specs(cfg):  # one word list per text column
        parts.append(
            (f"txt_{spec['column']}", text_transformer(spec), text_feature_name(spec["column"]))
        )  # a string -> 1-D text input
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=1.0)
