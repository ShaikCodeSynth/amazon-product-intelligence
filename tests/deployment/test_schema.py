import pandas as pd
import pytest

from src.deployment.schema import InputError, validate_frame, validate_product


def test_good_product_is_cleaned(good_product, limits):
    row = validate_product(good_product, limits).iloc[0]
    assert row["discounted_price"] == 399.0  # '₹399' -> 399
    assert row["rating_count"] == 24269  # '24,269' -> 24269
    assert row["discount_percentage"] == 64.0  # calculated from the prices
    assert row["product_id"] == "row_1"  # created when missing


def test_discounted_above_actual_gives_one_clear_message(good_product, limits):
    with pytest.raises(InputError) as err:
        validate_product({**good_product, "discounted_price": 5000}, limits)
    assert err.value.messages == ["discounted price cannot be higher than actual price"]


def test_every_problem_is_reported(good_product, limits):
    bad = {**good_product, "rating_count": "-5", "main_category": "", "review_title": " "}
    with pytest.raises(InputError) as err:
        validate_product(bad, limits)
    text = " ".join(err.value.messages)
    assert "rating count" in text and "main category" in text and "review title" in text


def test_missing_columns_raise(limits):
    with pytest.raises(InputError, match="Missing column"):
        validate_frame(pd.DataFrame({"discounted_price": [1]}), limits)


def test_frame_keeps_good_rows_and_lists_bad_ones(good_product, limits):
    frame = pd.DataFrame([good_product, {**good_product, "actual_price": "abc"}])
    valid, problems = validate_frame(frame, limits)
    assert len(valid) == 1
    assert problems["row"].tolist() == [2]
    assert "actual price must be a number" in problems["message"].tolist()


def test_required_columns_follow_the_model_inputs():
    from src.deployment.schema import REQUIRED, required_columns

    assert required_columns() == REQUIRED
    assert required_columns(
        ["discounted_price", "actual_price", "main_category", "sub_category", "about_product"]
    ) == ["discounted_price", "actual_price", "main_category", "sub_category"]


def test_new_listing_rows_need_no_review_columns(limits):
    import pandas as pd

    from src.deployment.schema import required_columns, validate_frame

    required = required_columns(["discounted_price", "actual_price", "main_category", "sub_category"])
    frame = pd.DataFrame(
        [
            {
                "discounted_price": "399",
                "actual_price": "999",
                "main_category": "Electronics",
                "sub_category": "Cables",
            }
        ]
    )
    valid, problems = validate_frame(frame, limits, required)
    assert len(valid) == 1 and problems.empty
