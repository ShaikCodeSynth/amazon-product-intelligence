"""Choose the decision threshold from the cost of each kind of mistake.

A probability >= threshold means 'high rating'. 0.5 is only right when both
mistakes cost the same AND the probabilities are well calibrated. Here the
threshold with the lowest total cost is picked:

    cost(t) = cost_fp x false positives(t) + cost_fn x false negatives(t)

on OUT-OF-FOLD predictions of the training data (each product predicted by a
model that did not see it), so the test set stays untouched for the final score.
"""

import numpy as np
import pandas as pd


def cost_table(y_true, prob, cost_fp: float, cost_fn: float, grid: list[float]) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    start, stop, step = grid
    rows = []
    for t in np.round(np.arange(start, stop + step / 2, step), 4):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        rows.append(
            {
                "threshold": float(t),
                "false_positives": fp,
                "false_negatives": fn,
                "cost": cost_fp * fp + cost_fn * fn,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(
    y_true, prob, cost_fp: float, cost_fn: float, grid: list[float]
) -> tuple[float, pd.DataFrame]:
    """Threshold with the lowest cost; ties go to the one closest to 0.5."""
    table = cost_table(y_true, prob, cost_fp, cost_fn, grid)
    best = table[table["cost"] == table["cost"].min()]
    t = float(best.loc[(best["threshold"] - 0.5).abs().idxmin(), "threshold"])
    return t, table
