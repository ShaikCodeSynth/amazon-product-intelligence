from src.analysis.analyses import reviews_users


def test_review_and_user_counts(data, cfg):
    result = reviews_users.run(data, cfg)
    assert result.metrics["Review rows"] == "8"
    assert result.metrics["Unique reviews"] == "7"               # R1 is on 2 products
    assert result.metrics["Shared reviews"].startswith("1 ")
    assert result.metrics["Repeat reviewers"].startswith("1 ")   # U3 wrote R3 and R4


def test_reviews_per_product_table(data, cfg):
    table = reviews_users.run(data, cfg).tables["reviews_per_product"]
    assert dict(zip(table["reviews_in_data"], table["products"])) == {1: 4, 2: 2}
