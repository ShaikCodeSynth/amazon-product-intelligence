import pytest

from src.modeling import predict
from src.modeling.estimators import make_pipeline
from src.modeling.features.build_features import build_feature_table


def test_save_load_predict_roundtrip(products, cfg, tmp_path):
    X, y = build_feature_table(products, cfg)
    model = make_pipeline("logistic_regression", X, cfg).fit(X, y)
    predict.save_model(model, {"model": "logistic_regression"}, tmp_path)

    loaded, meta = predict.load_model(tmp_path)
    assert meta["model"] == "logistic_regression"
    assert "scikit_learn" in meta and "saved_at" in meta

    result = predict.predict(loaded, X.head(4))
    assert list(result.columns) == ["product_id", "prob_high_rating", "predicted_high_rating"]
    assert result["prob_high_rating"].between(0, 1).all()
    assert result["predicted_high_rating"].tolist() == y.head(4).tolist()


def test_load_without_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        predict.load_model(tmp_path)
