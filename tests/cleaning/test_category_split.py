import pytest

from src.cleaning.steps import category_split


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Computers&Accessories", "Computers & Accessories"),
        ("HomeTheater,TV&Video", "Home Theater, TV & Video"),
        ("USBCables", "USB Cables"),
        ("Electronics", "Electronics"),
    ],
)
def test_readable_names(raw, expected):
    assert category_split.readable(raw) == expected


def test_run_adds_columns_after_category(raw_df, cfg):
    out = category_split.run(raw_df, cfg).df
    cols = list(out.columns)
    i = cols.index("category")
    assert cols[i + 1 : i + 4] == ["main_category", "sub_category", "product_type"]
    assert out.loc[0, "main_category"] == "Computers & Accessories"
    assert out.loc[0, "sub_category"] == "Accessories & Peripherals"
    assert out.loc[0, "product_type"] == "USB Cables"
