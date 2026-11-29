"""Baseline: always predicts the most common class.

Any real model must beat this. If it does not, it has learned nothing useful.
"""

from sklearn.dummy import DummyClassifier


def make(params: dict) -> DummyClassifier:
    return DummyClassifier(strategy=params.get("strategy", "most_frequent"))
