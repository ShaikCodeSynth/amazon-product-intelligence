import pandas as pd
import pytest

from src.cleaning.steps import reviews


def _df():
    return pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "review_id": ["R1,R2,R3", "R4"],
            "user_id": ["U1,U2,U3", "U4"],
            "user_name": ["Ann,Bob,Cat", "Dan,Extra"],  # P2 count does not match
        }
    )


CFG = {
    "reviews_table": {
        "key": "product_id",
        "separator": ",",
        "split_columns": ["review_id", "user_id"],
        "optional_columns": ["user_name"],
    }
}


def test_one_row_per_review():
    out = reviews.run(_df(), CFG).df
    assert len(out) == 4
    assert out["review_id"].tolist() == ["R1", "R2", "R3", "R4"]
    assert out["review_position"].tolist() == [1, 2, 3, 1]


def test_user_name_only_where_count_matches():
    out = reviews.run(_df(), CFG).df
    assert out["user_name"].tolist()[:3] == ["Ann", "Bob", "Cat"]
    assert pd.isna(out["user_name"].iloc[3])


def test_mismatched_split_columns_raise():
    bad = _df().assign(user_id=["U1,U2", "U4"])
    with pytest.raises(ValueError):
        reviews.run(bad, CFG)
