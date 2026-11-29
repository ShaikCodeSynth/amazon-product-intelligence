import pandas as pd
import pytest

from src.deployment.schema import InputError
from src.deployment.service import confidence
from tests.deployment.conftest import make_products


def test_predict_one_high_and_not_high(service, good_product):
    high = service.predict_one(good_product)
    assert high["prediction"] == "High rating" and high["prob_high_rating"] > 0.5
    assert {"excellent", "great", "excellent product"} & set(high["words"]["high"])

    low = service.predict_one({**good_product, "review_title": "bad product,waste of money"})
    assert low["prediction"] == "Not high"
    assert "bad" in low["words"]["not_high"]


def test_predict_one_rejects_bad_input(service, good_product):
    with pytest.raises(InputError):
        service.predict_one({**good_product, "discounted_price": 99999})


def test_predict_frame(service):
    frame = make_products(10).drop(columns=["rating"])
    frame.loc[0, "review_title"] = ""                      # one broken row
    predictions, problems = service.predict_frame(frame, max_rows=100)
    assert len(predictions) == 9 and problems["row"].tolist() == [1]
    assert set(predictions["prediction"]) <= {"High rating", "Not high"}


def test_predict_frame_row_limit(service):
    with pytest.raises(ValueError, match="limit"):
        service.predict_frame(make_products(10), max_rows=5)


def test_category_options(service):
    options = service.category_options()
    assert options["main_category"] == ["Electronics", "Home & Kitchen"]


@pytest.mark.parametrize("prob, label", [(0.95, "Strong"), (0.30, "Moderate"),
                                         (0.55, "Weak (close call)")])
def test_confidence(prob, label):
    assert confidence(prob) == label
