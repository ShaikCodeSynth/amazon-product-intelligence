import pandas as pd

from src.cleaning.validation import validate

CFG = {
    "validation": {
        "unique": ["product_id"],
        "not_null": ["product_id", "rating"],
        "ranges": {"rating": [1, 5]},
        "comparisons": [["discounted_price", "<=", "actual_price"]],
    }
}


def _df(**changes):
    df = pd.DataFrame(
        {
            "product_id": ["A", "B", "C"],
            "rating": [4.0, 3.5, 5.0],
            "discounted_price": [100.0, 200.0, 300.0],
            "actual_price": [150.0, 250.0, 350.0],
        }
    )
    for col, values in changes.items():
        df[col] = values
    return df


def test_clean_data_passes_all_rules():
    result = validate(_df(), CFG)
    assert all(r.passed for r in result.rules)
    assert len(result.valid) == 3 and result.invalid.empty


def test_out_of_range_row_goes_to_quarantine():
    result = validate(_df(rating=[4.0, 7.0, 5.0]), CFG)
    assert len(result.valid) == 2
    assert result.invalid["quarantine_reason"].iloc[0] == "rating in [1, 5]"


def test_comparison_rule():
    result = validate(_df(discounted_price=[100.0, 999.0, 300.0]), CFG)
    assert result.invalid["product_id"].tolist() == ["B"]


def test_pattern_rule():
    cfg = {"validation": {"patterns": {"product_id": "[A-Z0-9]{3}"}}}
    result = validate(_df(product_id=["AB1", "bad-id", "XY9"]), cfg)
    assert result.invalid["product_id"].tolist() == ["bad-id"]
    assert result.invalid["quarantine_reason"].iloc[0] == "product_id matches format"


def test_duplicate_id_fails_dataset_rule():
    result = validate(_df(product_id=["A", "A", "C"]), CFG)
    assert not result.dataset_ok
