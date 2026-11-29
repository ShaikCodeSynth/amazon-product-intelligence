"""Random forest: many decision trees that vote.

Captures non-linear patterns (e.g. 'cheap AND many ratings'). Less easy to
explain than logistic regression, but often stronger.
"""

from sklearn.ensemble import RandomForestClassifier


def make(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=params.get("n_estimators", 300),
                                  max_depth=params.get("max_depth"),
                                  min_samples_leaf=params.get("min_samples_leaf", 1),
                                  class_weight=params.get("class_weight"),
                                  random_state=params.get("random_state", 42),
                                  n_jobs=-1)
