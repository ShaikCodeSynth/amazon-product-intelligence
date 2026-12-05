"""Shared test setup: small models of both modes, registered in a temporary folder.

The tests never touch the real models/ folder or the real prediction log, so
they work even before the real models have been trained.
"""

import numpy as np
import pandas as pd
import pytest

from src.deployment.config import LOG_ENV, load_config
from src.deployment.service import PredictionService
from src.modeling import registry
from src.modeling.config import DEFAULT_CONFIG as MODELING_CONFIG
from src.modeling.config import for_mode, model_inputs
from src.modeling.config import load_config as load_modeling_config
from src.modeling.estimators import make_pipeline
from src.modeling.features.build_features import build_feature_table
from src.monitoring.drift import build_reference

GATE = {"min_f1_gain_over_baseline": 0.05, "max_cv_f1_loss": 0.01}


def metadata(mode: str, f1: float = 0.8, cv_f1: float = 0.7, threshold: float = 0.5) -> dict:
    return {
        "model": "logistic_regression",
        "mode": mode,
        "goal": "rating >= 4.2",
        "test_scores": {"f1": f1},
        "baseline_test_f1": 0.0,
        "cv_f1_mean": cv_f1,
        "decision": {"threshold": threshold},
        "trained_on_rows": 60,
    }


def make_products(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    high = np.arange(n) % 2 == 0
    price = rng.uniform(100, 5000, n).round()
    return pd.DataFrame(
        {
            "product_id": [f"P{i}" for i in range(n)],
            "discounted_price": price,
            "actual_price": (price * 1.5).round(),
            "discount_percentage": [33.0] * n,
            "rating": np.where(high, 4.5, 3.5),
            "rating_count": pd.array(rng.integers(10, 50_000, n), dtype="Int64"),
            "reviews_in_data": pd.array([2] * n, dtype="Int64"),
            "main_category": np.where(np.arange(n) % 3 == 0, "Electronics", "Home & Kitchen"),
            "sub_category": np.where(np.arange(n) % 4 == 0, "Cables", "Kitchen"),
            "review_title": [
                "excellent product,great quality" if h else "bad product,waste of money" for h in high
            ],
            "review_content": ["works great, very happy" if h else "broke quickly, unhappy" for h in high],
            "about_product": ["fast charging cable" if i % 2 else "steel kitchen tool" for i in range(n)],
        }
    )


def small_model(mode: str):
    cfg = load_modeling_config()
    for spec in cfg["features"]["text"]:
        spec["min_df"] = 1
    cfg["features"]["min_category_count"] = 2
    cfg = for_mode(cfg, mode)
    products = make_products()
    X, y = build_feature_table(products, cfg)
    model = make_pipeline("logistic_regression", X, cfg).fit(X, y)
    f = cfg["features"]
    inputs = model_inputs(cfg)
    reference = build_reference(
        products,
        [c for c in inputs if c in f["numeric"]],
        f["categorical"],
        [s["column"] for s in f["text"]],
        model.predict_proba(X)[:, 1],
    )
    reference["holdout_ids"] = products["product_id"].tolist()
    return model, reference


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    for mode in ("reviewed", "new_listing"):
        model, reference = small_model(mode)
        registry.register(folder, model, metadata(mode), mode, GATE, reference)
    return folder


@pytest.fixture(autouse=True, scope="session")
def _private_prediction_log(tmp_path_factory):
    """Every test (incl. the app tests) logs to a temporary file, never the real log."""
    import os

    path = tmp_path_factory.mktemp("log") / "predictions.db"
    os.environ[LOG_ENV] = str(path)
    yield path
    os.environ.pop(LOG_ENV, None)


@pytest.fixture(scope="session")
def limits():
    return load_config()["input_limits"]


@pytest.fixture(scope="session")
def service(models_dir, limits):
    return PredictionService(models_dir, MODELING_CONFIG, limits, "reviewed")


@pytest.fixture
def logged_service(models_dir, limits, tmp_path):
    return PredictionService(models_dir, MODELING_CONFIG, limits, "reviewed", tmp_path / "log.db")


@pytest.fixture(scope="session")
def new_listing_service(models_dir, limits):
    return PredictionService(models_dir, MODELING_CONFIG, limits, "new_listing")


@pytest.fixture
def good_product():
    return {
        "discounted_price": "₹399",
        "actual_price": "1,099",
        "rating_count": "24,269",
        "reviews_in_data": 2,
        "main_category": "Electronics",
        "sub_category": "Cables",
        "review_title": "Excellent product,Great quality",
    }
