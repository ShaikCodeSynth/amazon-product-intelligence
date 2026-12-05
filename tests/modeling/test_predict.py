from src.modeling import predict
from src.modeling.estimators import make_pipeline
from src.modeling.features.build_features import build_feature_table


def test_predict_returns_probabilities_and_labels(products, cfg):
    X, y = build_feature_table(products, cfg)
    model = make_pipeline("logistic_regression", X, cfg).fit(X, y)

    result = predict.predict(model, X.head(4))
    assert list(result.columns) == ["product_id", "prob_high_rating", "predicted_high_rating"]
    assert result["prob_high_rating"].between(0, 1).all()
    assert result["predicted_high_rating"].tolist() == y.head(4).tolist()


def test_threshold_moves_the_labels(products, cfg):
    X, y = build_feature_table(products, cfg)
    model = make_pipeline("logistic_regression", X, cfg).fit(X, y)
    assert predict.predict(model, X, threshold=0.0)["predicted_high_rating"].all()
    assert not predict.predict(model, X, threshold=1.01)["predicted_high_rating"].any()
