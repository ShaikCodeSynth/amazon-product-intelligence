from src.analysis.analyses import ratings


def test_rating_by_discount_band(data, cfg):
    table = ratings.rating_by_band(data.products, "discount_percentage",
                                   cfg["settings"]["discount_bands"], "discount_band")
    row = table.set_index(table["discount_band"].astype(str)).loc["75-100%"]
    assert row["products"] == 1 and row["avg_rating"] == 4.0


def test_run_outputs(data, cfg):
    result = ratings.run(data, cfg)
    assert result.metrics["Rated below 3.5"].startswith("16.7%")    # 1 of 6
    assert set(result.figures) == {"rating_distribution", "rating_by_discount_band"}
