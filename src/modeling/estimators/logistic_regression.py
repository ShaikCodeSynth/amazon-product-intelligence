"""Logistic regression: a simple, explainable model.

Each feature gets a weight: positive pushes towards 'high rating',
negative towards 'not high'. class_weight='balanced' stops the model from
ignoring the smaller class.
"""

from sklearn.linear_model import LogisticRegression


def make(params: dict) -> LogisticRegression:
    return LogisticRegression(C=params.get("C", 1.0),
                              max_iter=params.get("max_iter", 2000),
                              class_weight=params.get("class_weight"),
                              solver="liblinear")
