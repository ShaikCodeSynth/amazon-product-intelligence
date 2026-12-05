import pandas as pd
import pytest

from src.cleaning.steps import text_cleaning, type_conversion


@pytest.mark.parametrize(
    "raw, remove, dtype, expected",
    [
        ("₹1,099", ["₹", ","], "float64", 1099.0),
        ("64%", ["%"], "float64", 64.0),
        ("4.2", [], "float64", 4.2),
        ("1,79,691", [","], "Int64", 179691),  # Indian comma grouping
        ("24,269", [","], "Int64", 24269),
    ],
)
def test_to_numeric_values(raw, remove, dtype, expected):
    result = type_conversion.to_numeric(pd.Series([raw]), remove, dtype)
    assert result.iloc[0] == expected


def test_to_numeric_bad_value_becomes_missing():
    result = type_conversion.to_numeric(pd.Series(["abc", "5"]), [], "float64")
    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 5.0


def test_run_sets_column_types(raw_df, cfg):
    df = text_cleaning.run(raw_df, cfg).df
    out = type_conversion.run(df, cfg).df
    assert out["discounted_price"].dtype == "float64"
    assert out["discount_percentage"].dtype == "float64"
    assert str(out["rating_count"].dtype) == "Int64"
    assert out.loc[2, "rating_count"] == 179691
