"""Model scores and evaluation charts.

accuracy          - share of all predictions that are right
precision         - of products predicted 'high', how many really are
recall            - of truly 'high' products, how many the model finds
f1                - balance of precision and recall (main score)
roc_auc           - how well the model ranks high above not-high (0.5 = guessing)
balanced_accuracy - accuracy that counts both classes equally
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from ..analysis import charts

CV_SCORING = ["f1", "roc_auc", "accuracy", "balanced_accuracy"]


def scores(y_true, y_pred, y_prob) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Scores of a trained model on a data set (the test set)."""
    prob = model.predict_proba(X)[:, 1]
    return scores(y, model.predict(X), prob)


def cross_validate_model(
    model, X: pd.DataFrame, y: pd.Series, folds: int, random_state: int, groups: pd.Series | None = None
) -> dict[str, float]:
    """Mean and std of each score over k folds of the TRAINING data.
    With groups, variants of one product stay in the same fold."""
    if groups is not None:
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=random_state)
    else:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    result = cross_validate(model, X, y, groups=groups, cv=cv, scoring=CV_SCORING, n_jobs=1)
    out = {}
    for metric in CV_SCORING:
        values = result[f"test_{metric}"]
        out[f"cv_{metric}_mean"] = float(np.nanmean(values))
        out[f"cv_{metric}_std"] = float(np.nanstd(values))
    return out


# ---- charts ---------------------------------------------------------------
def confusion_matrix_figure(model, X, y, model_label: str):
    cm = confusion_matrix(y, model.predict(X), labels=[0, 1])
    fig, ax = charts.new_figure(
        f"Confusion matrix - {model_label}", f"Test set, {len(y):,} products", height=4.6
    )
    ax.imshow(cm, cmap=charts.sequential_cmap(), vmin=0)
    names = ["Not high", "High"]
    ax.set_xticks([0, 1], [f"Predicted\n{n}" for n in names])
    ax.set_yticks([0, 1], [f"Actual\n{n}" for n in names])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm[i].sum() if cm[i].sum() else 0
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({share:.0%} of row)",
                ha="center",
                va="center",
                fontsize=11,
                color="#ffffff" if cm[i, j] > cm.max() * 0.55 else charts.color("ink"),
            )
    return fig


def roc_figure(models: dict, X, y):
    """ROC curves of all models in one chart (one colour per model, fixed order)."""
    fig, ax = charts.new_figure(
        "ROC curve - test set",
        "Higher and further left is better; dashed line = guessing (the baseline, AUC 0.50)",
        height=5.2,
    )
    slot_colors = [charts.color("primary"), charts.color("secondary"), charts.color("tertiary")]
    ax.plot([0, 1], [0, 1], linestyle="--", color=charts.color("axis"), linewidth=1.2)
    # The baseline's curve IS the diagonal, so it is shown by the dashed line only
    real = {k: m for k, m in models.items() if k.lower() != "baseline"}
    for color, (label, model) in zip(slot_colors, real.items(), strict=False):
        prob = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, prob)
        auc = roc_auc_score(y, prob)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{label} (AUC {auc:.2f})")
    ax.set_xlabel("False positive rate (not-high predicted as high)")
    ax.set_ylabel("True positive rate (high found)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    return fig
