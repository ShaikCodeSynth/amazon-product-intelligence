from src.analysis.analyses import categories


def test_category_table(data):
    table = categories.category_table(data.products, "main_category")
    assert table["main_category"].tolist()[0] == "Home"          # most products first
    assert table.set_index("main_category").loc["Home", "products"] == 3


def test_small_categories_left_out_of_averages(data, cfg):
    result = categories.run(data, cfg)                           # min_category_products = 2
    assert "Toys" not in result.metrics["Most discounted"]
    assert "Toys" not in result.metrics["Least discounted"]
    assert result.metrics["Small categories"].startswith("1 with")
