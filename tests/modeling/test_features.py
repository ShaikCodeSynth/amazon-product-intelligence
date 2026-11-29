import numpy as np
import pandas as pd

from src.modeling.features.build_features import (build_feature_table, text_feature_name,
                                                  make_preprocessor, numeric_columns)
from src.modeling.features.numeric_features import add_numeric
from src.modeling.features.text_features import clean_titles


def test_clean_titles():
    s = pd.Series(["Great Product!,Value for money", None])
    assert clean_titles(s).tolist() == ["great product value for money", ""]


def test_log_columns_renamed_and_transformed():
    df = pd.DataFrame({"price": [0.0, np.e - 1], "pct": [10.0, 20.0]})
    out = add_numeric(df, ["price", "pct"], ["price"])
    assert list(out.columns) == ["log_price", "pct"]
    assert out["log_price"].round(6).tolist() == [0.0, 1.0]


def test_feature_table_has_no_rating(products, cfg):
    X, y = build_feature_table(products, cfg)
    assert "rating" not in X.columns                      # no target leakage
    for col in ("review_title", "review_content", "about_product"):
        assert text_feature_name(col) in X.columns
    assert y.tolist() == (products["rating"] >= 4.2).astype(int).tolist()
    assert numeric_columns(X, cfg) == ["log_discounted_price", "log_actual_price",
                                       "discount_percentage", "log_rating_count",
                                       "reviews_in_data"]


def test_preprocessor_handles_unseen_category(products, cfg):
    X, _ = build_feature_table(products, cfg)
    pre = make_preprocessor(X, cfg).fit(X)
    new = X.head(1).copy()
    new["main_category"] = "Brand New Category"
    assert pre.transform(new).shape[1] == pre.transform(X.head(1)).shape[1]
