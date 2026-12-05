"""Shared test data: 60 products where the review titles clearly reveal the rating.

High-rated products have titles like 'great product,excellent' and low-rated
ones 'bad quality,waste of money', so a working model must learn it easily.
Products P0 and P1 share a review (variants) to test the group split.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis import charts
from src.modeling.config import load_config


@pytest.fixture
def cfg():
    config = load_config()
    for spec in config["features"]["text"]:
        spec["min_df"] = 1
    config["features"]["min_category_count"] = 2
    config["cross_validation"]["folds"] = 3
    config["models"]["random_forest"]["n_estimators"] = 30
    charts.setup(config["charts"])
    yield config
    plt.close("all")


@pytest.fixture
def products():
    rng = np.random.default_rng(0)
    n = 60
    high = np.arange(n) % 2 == 0
    good = ["great product,excellent quality", "awesome,works great", "excellent,love it"]
    bad = ["bad quality,waste of money", "poor,stopped working", "bad,not worth it"]
    titles = [good[i % 3] if h else bad[i % 3] for i, h in enumerate(high)]
    review_ids = [f"R{i}a,R{i}b" for i in range(n)]
    review_ids[1] = "R0a,R1b"  # P1 shares a review with P0
    price = rng.uniform(100, 5000, n).round()
    return pd.DataFrame(
        {
            "product_id": [f"P{i}" for i in range(n)],
            "discounted_price": price,
            "actual_price": (price * rng.uniform(1.1, 3, n)).round(),
            "discount_percentage": rng.uniform(5, 80, n).round(),
            "rating": np.where(high, rng.uniform(4.2, 4.8, n), rng.uniform(3.0, 4.1, n)).round(1),
            "rating_count": pd.array(rng.integers(10, 50_000, n), dtype="Int64"),
            "reviews_in_data": pd.array([2] * n, dtype="Int64"),
            "main_category": np.where(np.arange(n) % 3 == 0, "Electronics", "Home & Kitchen"),
            "sub_category": np.where(np.arange(n) % 4 == 0, "Cables", "Kitchen"),
            "review_title": titles,
            "review_content": [
                t.replace(",", ". ") + ". Would recommend." if h else t.replace(",", ". ") + ". Returned it."
                for t, h in zip(titles, high, strict=True)
            ],
            "about_product": ["USB cable|fast charging" if i % 2 else "Kitchen tool|steel" for i in range(n)],
            "review_id": review_ids,
        }
    )
