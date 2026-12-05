"""How sure are the test scores? Bootstrap ranges.

The test set has only a few hundred products, so a score like F1 0.76 could
easily have been 0.72 or 0.80 with another sample. The test set is resampled
with replacement many times; the middle 95% of the scores is the range shown
next to every number.
"""

import numpy as np

from .evaluation import scores


def bootstrap_scores(
    y_true, prob, threshold: float, samples: int = 1000, confidence: float = 0.95, random_state: int = 42
) -> dict[str, dict]:
    """{metric: {"value", "low", "high"}} for every score in evaluation.scores."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    point = scores(y, pred, p)
    rng = np.random.default_rng(random_state)
    draws = {k: [] for k in point}
    for _ in range(samples):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:  # both classes needed for ROC-AUC
            continue
        for k, v in scores(y[idx], pred[idx], p[idx]).items():
            draws[k].append(v)
    lo, hi = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    return {
        k: {
            "value": round(float(point[k]), 4),
            "low": round(float(np.nanpercentile(draws[k], lo)), 4),
            "high": round(float(np.nanpercentile(draws[k], hi)), 4),
        }
        for k in point
    }
