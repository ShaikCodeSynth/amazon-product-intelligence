import pandas as pd
import pytest

from src.modeling.features.target import class_balance, make_target


def test_threshold_is_inclusive():
    df = pd.DataFrame({"rating": [4.1, 4.2, 4.5]})
    assert make_target(df, "rating", 4.2, "is_high").tolist() == [0, 1, 1]


def test_missing_rating_raises():
    with pytest.raises(ValueError):
        make_target(pd.DataFrame({"rating": [4.0, None]}), "rating", 4.2, "is_high")


def test_class_balance_text():
    assert class_balance(pd.Series([1, 0, 0, 1])) == \
        "High: 2 (50.0%) | Not high: 2 (50.0%)"
