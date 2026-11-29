import pandas as pd
import pytest

from src.cleaning.steps import missing_values


def _df():
    return pd.DataFrame({
        "product_id": ["A", "B", "C"],
        "rating": [4.0, None, 5.0],
        "rating_count": pd.array([10, 20, pd.NA], dtype="Int64"),
    })


def _cfg(strategy):
    return {"missing_values": {"strategy": strategy}}


def test_quarantine_moves_rows_with_reason():
    result = missing_values.run(_df(), _cfg({"rating": "quarantine",
                                             "rating_count": "quarantine"}))
    assert result.df["product_id"].tolist() == ["A"]
    assert len(result.quarantined) == 2
    assert set(result.quarantined["quarantine_reason"]) == {"missing rating",
                                                            "missing rating_count"}


def test_median_and_zero_fill():
    result = missing_values.run(_df(), _cfg({"rating": "median", "rating_count": "zero"}))
    assert result.df["rating"].tolist() == [4.0, 4.5, 5.0]
    assert result.df["rating_count"].tolist() == [10, 20, 0]
    assert result.quarantined is None


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        missing_values.run(_df(), _cfg({"rating": "guess"}))
