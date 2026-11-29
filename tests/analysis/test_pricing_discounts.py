from src.analysis.analyses import pricing_discounts
from src.analysis.data_loader import add_bands


def test_add_bands_open_upper_edge():
    import pandas as pd
    bands = add_bands(pd.Series([50, 200, 999, 7000]), [0, 200, 1000, None],
                      ["low", "mid", "high"])
    assert bands.astype(str).tolist() == ["low", "mid", "mid", "high"]


def test_price_band_counts(data, cfg):
    table = pricing_discounts.price_band_table(data.products, cfg["settings"]["price_bands"])
    counts = dict(zip(table["price_band"].astype(str), table["products"]))
    assert counts["Under ₹200"] == 2          # 100, 150
    assert counts["₹5,000+"] == 1             # 6000
    assert table["products"].sum() == 6


def test_run_outputs(data, cfg):
    result = pricing_discounts.run(data, cfg)
    assert len(result.tables["top_discounts"]) == 3          # top_n = 3
    assert result.tables["top_discounts"]["discount_percentage"].iloc[0] == 75.0
    assert set(result.figures) == {"discount_distribution", "discount_by_price_band"}
