"""Shared test setup: a small model trained in a temporary folder.

The tests never touch the real models/ folder, so they work even before
the real model has been trained.
"""

import numpy as np
import pandas as pd
import pytest

from src.deployment.config import load_config
from src.deployment.service import PredictionService
from src.modeling.config import DEFAULT_CONFIG as MODELING_CONFIG
from src.modeling.config import load_config as load_modeling_config
from src.modeling.estimators import make_pipeline
from src.modeling.features.build_features import build_feature_table
from src.modeling.predict import save_model


def make_products(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    high = np.arange(n) % 2 == 0
    price = rng.uniform(100, 5000, n).round()
    return pd.DataFrame({
        "product_id": [f"P{i}" for i in range(n)],
        "discounted_price": price,
        "actual_price": (price * 1.5).round(),
        "discount_percentage": [33.0] * n,
        "rating": np.where(high, 4.5, 3.5),
        "rating_count": pd.array(rng.integers(10, 50_000, n), dtype="Int64"),
        "reviews_in_data": pd.array([2] * n, dtype="Int64"),
        "main_category": np.where(np.arange(n) % 3 == 0, "Electronics", "Home & Kitchen"),
        "sub_category": np.where(np.arange(n) % 4 == 0, "Cables", "Kitchen"),
        "review_title": ["excellent product,great quality" if h else "bad product,waste of money"
                         for h in high],
        "review_content": ["works great, very happy" if h else "broke quickly, unhappy"
                           for h in high],
        "about_product": ["fast charging cable" if i % 2 else "steel kitchen tool"
                          for i in range(n)],
    })


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    cfg = load_modeling_config()
    for spec in cfg["features"]["text"]:
        spec["min_df"] = 1
    cfg["features"]["min_category_count"] = 2
    X, y = build_feature_table(make_products(), cfg)
    model = make_pipeline("logistic_regression", X, cfg).fit(X, y)
    folder = tmp_path_factory.mktemp("models")
    save_model(model, {"model": "logistic_regression", "goal": "rating >= 4.2",
                       "test_scores": {}, "trained_on_rows": len(X)}, folder)
    return folder


@pytest.fixture(scope="session")
def limits():
    return load_config()["input_limits"]


@pytest.fixture(scope="session")
def service(models_dir, limits):
    return PredictionService(models_dir, MODELING_CONFIG, limits, threshold=0.5)


@pytest.fixture
def good_product():
    return {"discounted_price": "₹399", "actual_price": "1,099", "rating_count": "24,269",
            "reviews_in_data": 2, "main_category": "Electronics", "sub_category": "Cables",
            "review_title": "Excellent product,Great quality"}
