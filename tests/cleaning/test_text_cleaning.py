import pandas as pd

from src.cleaning.steps import text_cleaning


def test_clean_text_trims_and_collapses_spaces():
    s = pd.Series(["  Big   TV  ", "line\nbreak", "ok"])
    assert text_cleaning.clean_text(s).tolist() == ["Big TV", "line break", "ok"]


def test_replace_placeholders_is_case_insensitive():
    s = pd.Series(["NA", "null", "|", "", "real value"])
    result = text_cleaning.replace_placeholders(s, ["na", "null", "|", ""])
    assert result.isna().tolist() == [True, True, True, True, False]


def test_run_marks_placeholders_as_missing(raw_df, cfg):
    out = text_cleaning.run(raw_df, cfg).df
    assert pd.isna(out.loc[3, "rating"])          # '|'
    assert pd.isna(out.loc[4, "rating_count"])    # ''
    assert out.loc[4, "product_name"] == "Big TV"


def test_run_does_not_change_input(raw_df, cfg):
    before = raw_df.copy()
    text_cleaning.run(raw_df, cfg)
    pd.testing.assert_frame_equal(raw_df, before)
