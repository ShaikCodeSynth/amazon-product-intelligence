import pandas as pd
import pytest

from src.cleaning.steps import outlier_flags

CFG = {"outlier_flags": {"method": "iqr", "iqr_multiplier": 1.5, "columns": ["price"]}}


def test_iqr_bounds():
    low, high = outlier_flags.iqr_bounds(pd.Series([1, 2, 3, 4, 5]), 1.5)
    assert (low, high) == (-1.0, 7.0)


def test_flags_extreme_values_and_keeps_rows():
    df = pd.DataFrame({"price": [10, 12, 11, 13, 12, 1000]})
    out = outlier_flags.run(df, CFG).df
    assert len(out) == len(df)                                 # nothing removed
    assert out["is_price_outlier"].tolist() == [False] * 5 + [True]


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        outlier_flags.run(pd.DataFrame({"price": [1]}),
                          {"outlier_flags": {"method": "zscore", "columns": ["price"]}})
