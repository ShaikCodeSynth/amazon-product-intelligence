import pytest

from src.modeling.estimators import ESTIMATORS, make_pipeline
from src.modeling.features.build_features import build_feature_table
from src.modeling.split import split_data


@pytest.fixture
def split(products, cfg):
    X, y = build_feature_table(products, cfg)
    return split_data(X, y, cfg["split"])


def test_baseline_predicts_one_class(split, cfg):
    model = make_pipeline("baseline", split.X_train, cfg).fit(split.X_train, split.y_train)
    assert len(set(model.predict(split.X_test))) == 1


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest"])
def test_models_learn_the_clear_pattern(split, cfg, name):
    model = make_pipeline(name, split.X_train, cfg).fit(split.X_train, split.y_train)
    accuracy = (model.predict(split.X_test) == split.y_test).mean()
    assert accuracy >= 0.9                                # titles reveal the answer


def test_unknown_model_raises(split, cfg):
    with pytest.raises(ValueError):
        make_pipeline("magic_model", split.X_train, cfg)


def test_registry():
    assert set(ESTIMATORS) == {"baseline", "logistic_regression", "random_forest"}
