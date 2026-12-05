"""Models. Each module has make(params) -> an untrained scikit-learn classifier.

The full model is always: preprocessor (features) + classifier, in one
Pipeline, so the same steps run in training, testing and prediction.
"""

from typing import Callable

import pandas as pd
from sklearn.pipeline import Pipeline

from ..features.build_features import make_preprocessor
from . import baseline, logistic_regression, random_forest

ESTIMATORS: dict[str, Callable] = {
    "baseline": baseline.make,
    "logistic_regression": logistic_regression.make,
    "random_forest": random_forest.make,
}


def make_pipeline(name: str, X: pd.DataFrame, cfg: dict) -> Pipeline:
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown model '{name}'. Available: {', '.join(ESTIMATORS)}")
    return Pipeline(
        [
            ("features", make_preprocessor(X, cfg)),
            ("model", ESTIMATORS[name](cfg["models"][name] or {})),
        ]
    )
