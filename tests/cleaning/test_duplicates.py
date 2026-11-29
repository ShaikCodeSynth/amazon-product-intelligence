import pandas as pd

from src.cleaning.steps import duplicates, text_cleaning, type_conversion


def _prepared(raw_df, cfg):
    df = text_cleaning.run(raw_df, cfg).df
    return type_conversion.run(df, cfg).df


def test_keeps_one_row_per_product(raw_df, cfg):
    out = duplicates.run(_prepared(raw_df, cfg), cfg).df
    assert out["product_id"].is_unique
    assert len(out) == 4


def test_keeps_copy_with_highest_rating_count(raw_df, cfg):
    out = duplicates.run(_prepared(raw_df, cfg), cfg).df
    kept = out.loc[out["product_id"] == "A1", "rating_count"].iloc[0]
    assert kept == 179691


def test_missing_keep_by_value_goes_last():
    df = pd.DataFrame({"id": ["X", "X"], "count": pd.array([pd.NA, 10], dtype="Int64")})
    out = duplicates.deduplicate(df, "id", "count")
    assert out["count"].iloc[0] == 10
