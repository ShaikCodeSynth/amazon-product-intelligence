"""Write reports/modeling/model_report.md: results in plain language."""

from datetime import datetime
from pathlib import Path

import pandas as pd

LABELS = {"baseline": "Baseline", "logistic_regression": "Logistic regression",
          "random_forest": "Random forest"}


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_report(path: Path, cfg: dict, n_products: int, balance: str, split_sizes: tuple,
                 results: pd.DataFrame, best: str, weights: pd.DataFrame,
                 figures: list[Path]) -> None:
    t = cfg["target"]
    best_row = results.set_index("model").loc[best]
    base_row = results.set_index("model").loc["baseline"]
    top_pos = weights[weights.iloc[:, 1] > 0].head(5)["feature"].tolist() \
        if weights.columns[1] == "weight" else weights.head(5)["feature"].tolist()
    top_neg = weights[weights.iloc[:, 1] < 0].head(5)["feature"].tolist() \
        if weights.columns[1] == "weight" else []

    lines = [
        "# Amazon Sales Dataset - Model Report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        "## Goal",
        "",
        f"Predict if a product is **highly rated** ({t['source']} >= {t['threshold']}) from its "
        "price, discount, popularity, category, review titles, review texts and product description.",
        "",
        f"- Products: {n_products:,} | {balance}",
        f"- Train / test: {split_sizes[0]:,} / {split_sizes[1]:,} products "
        f"(test set never used for training)",
        "",
        "## Results (test set)",
        "",
        _table(results[["model", "test_accuracy", "test_precision", "test_recall", "test_f1",
                        "test_roc_auc", "cv_f1_mean"]].assign(
            model=lambda d: d["model"].map(LABELS))),
        "",
        f"**Best model: {LABELS[best]}** (highest cross-validated F1). On the test set it "
        f"reaches F1 {best_row['test_f1']:.2f} and ROC-AUC {best_row['test_roc_auc']:.2f}, "
        f"versus F1 {base_row['test_f1']:.2f} / ROC-AUC {base_row['test_roc_auc']:.2f} for "
        f"the baseline.",
        "",
        "## What drives the prediction",
        "",
        f"- Towards high rating: {', '.join(top_pos) or '-'}",
        f"- Towards not high: {', '.join(top_neg) or '-'}",
        "",
        "## Charts",
        "",
        *[f"![{p.stem}]({p.relative_to(path.parent).as_posix()})\n" for p in figures],
        "## Limits",
        "",
        "- Reviews are written by customers who already rated the product, so the "
        "model suits judging products that have reviews - not brand-new listings.",
        "- 1,348 products is a small dataset; scores can move a few points with a different split.",
        "- Colour/size variants share reviews; they are kept on the same side of the "
        "train/test split (group split) so the test score is not inflated.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
