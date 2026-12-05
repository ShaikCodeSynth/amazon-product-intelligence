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
    frame.loc[0, "review_title"] = ""  # one broken row
    predictions, problems = service.predict_frame(frame, max_rows=100)
    assert len(predictions) == 9 and problems["row"].tolist() == [1]
    assert set(predictions["prediction"]) <= {"High rating", "Not high"}


def test_predict_frame_row_limit(service):
    with pytest.raises(ValueError, match="limit"):
        service.predict_frame(make_products(10), max_rows=5)


def test_category_options(service):
    options = service.category_options()
    assert options["main_category"] == ["Electronics", "Home & Kitchen"]


@pytest.mark.parametrize("prob, label", [(0.95, "Strong"), (0.30, "Moderate"), (0.55, "Weak (close call)")])
def test_confidence(prob, label):
    assert confidence(prob) == label


# ---- production behaviour ---------------------------------------------------------
def test_service_uses_live_version_and_its_threshold(service):
    assert service.version == "reviewed-v1"
    assert service.threshold == 0.5  # from the version's metadata


def test_threshold_moves_the_decision(models_dir, limits, good_product):
    from src.deployment.service import PredictionService
    from src.modeling.config import DEFAULT_CONFIG

    strict = PredictionService(models_dir, DEFAULT_CONFIG, limits, "reviewed", threshold=0.999)
    result = strict.predict_one(good_product)
    assert result["prob_high_rating"] < 0.999 and result["prediction"] == "Not high"


def test_new_listing_needs_no_reviews(new_listing_service):
    assert new_listing_service.required == [
        "discounted_price",
        "actual_price",
        "main_category",
        "sub_category",
    ]
    result = new_listing_service.predict_one(
        {
            "discounted_price": 399,
            "actual_price": 1099,
            "main_category": "Electronics",
            "sub_category": "Cables",
            "about_product": "fast charging cable",
        }
    )
    assert result["model_version"] == "new_listing-v1"
    assert result["words"] == {"high": [], "not_high": []}  # no review titles in this mode


def test_reviewed_mode_still_requires_titles(service, good_product):
    with pytest.raises(InputError, match="review title"):
        service.predict_one({**good_product, "review_title": ""})


def test_contributions_explain_the_prediction(service, good_product):
    push = service.predict_one(good_product)["contributions"]
    assert list(push.columns) == ["feature", "push"] and len(push) > 0
    assert push["push"].abs().is_monotonic_decreasing


def test_predictions_are_logged(logged_service, good_product):
    from src.monitoring.prediction_log import read_log

    one = logged_service.predict_one(good_product)
    batch, _ = logged_service.predict_frame(make_products(5).drop(columns=["rating"]), 100)
    log = read_log(logged_service.log_file)
    assert len(log) == 6
    assert set(log["source"]) == {"form", "batch"}
    assert set(log["model_version"]) == {"reviewed-v1"}
    assert one["request_id"] in set(log["request_id"])
    assert set(batch["request_id"]) <= set(log["request_id"])
    assert log["discounted_price"].notna().all()  # inputs kept for drift checks


def test_batch_output_carries_audit_columns(service):
    predictions, _ = service.predict_frame(make_products(4).drop(columns=["rating"]), 100)
    assert {"model_version", "threshold", "request_id"} <= set(predictions.columns)


def test_tampered_model_is_refused(models_dir, limits, tmp_path):
    import shutil

    from src.deployment.service import PredictionService
    from src.modeling.config import DEFAULT_CONFIG
    from src.modeling.registry import IntegrityError

    copy = tmp_path / "models"
    shutil.copytree(models_dir, copy)
    with (copy / "reviewed-v1.joblib").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(IntegrityError):
        PredictionService(copy, DEFAULT_CONFIG, limits, "reviewed")
