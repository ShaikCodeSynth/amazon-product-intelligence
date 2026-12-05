"""Write reports/modeling/model_report.md: results in plain language."""

from datetime import datetime
from pathlib import Path

import pandas as pd

LABELS = {
    "baseline": "Baseline",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
}


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = [
        "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([head, sep, *rows])


def write_report(
    path: Path,
    cfg: dict,
    n_products: int,
    balance: str,
    split_sizes: tuple,
    results: pd.DataFrame,
    best: str,
    weights: pd.DataFrame,
    figures: list[Path],
    metadata: dict | None = None,
    version: dict | None = None,
) -> None:
    t = cfg["target"]
    best_row = results.set_index("model").loc[best]
    base_row = results.set_index("model").loc["baseline"]
    top_pos = (
        weights[weights.iloc[:, 1] > 0].head(5)["feature"].tolist()
        if weights.columns[1] == "weight"
        else weights.head(5)["feature"].tolist()
    )
    top_neg = (
        weights[weights.iloc[:, 1] < 0].head(5)["feature"].tolist() if weights.columns[1] == "weight" else []
    )

    mode = cfg.get("mode", "reviewed")
    f = cfg["features"]
    used = [
        *f["numeric"],
        *f["categorical"],
        *(s["column"] for s in (f["text"] if isinstance(f["text"], list) else [f["text"]])),
    ]
    lines = [
        f"# Amazon Sales Dataset - Model Report ({cfg.get('mode_label', mode)})",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}. Mode: `{mode}`.",
        "",
        "## Goal",
        "",
        f"Predict if a product is **highly rated** ({t['source']} >= {t['threshold']}) from: "
        f"{', '.join(used)}.",
        "",
        f"- Products: {n_products:,} | {balance}",
        f"- Train / test: {split_sizes[0]:,} / {split_sizes[1]:,} products "
        f"(test set never used for training)",
        "",
        "## Results (test set)",
        "",
        _table(
            results[
                [
                    "model",
                    "test_accuracy",
                    "test_precision",
                    "test_recall",
                    "test_f1",
                    "test_roc_auc",
                    "cv_f1_mean",
                ]
            ].assign(model=lambda d: d["model"].map(LABELS))
        ),
        "",
        f"**Best model: {LABELS[best]}** (highest cross-validated F1). On the test set it "
        f"reaches F1 {best_row['test_f1']:.2f} and ROC-AUC {best_row['test_roc_auc']:.2f}, "
        f"versus F1 {base_row['test_f1']:.2f} / ROC-AUC {base_row['test_roc_auc']:.2f} for "
        f"the baseline.",
        "",
        *(_release_lines(metadata, version) if metadata else []),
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
        (
            "- Reviews are written by customers who already rated the product, so this "
            "model suits judging products that have reviews - use the new_listing model for "
            "brand-new listings."
            if mode == "reviewed"
            else "- Uses only what is known before the first review (price, discount, category, "
            "description), so it is weaker than the reviewed model but valid for new listings."
        ),
        "- 1,348 products is a small dataset; scores can move a few points with a different split.",
        "- Colour/size variants share reviews; they are kept on the same side of the "
        "train/test split (group split) so the test score is not inflated.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _release_lines(meta: dict, version: dict | None) -> list[str]:
    r = meta["test_ranges"]
    d = meta["decision"]
    rows = ["| Score | Value | 95% range |", "| --- | --- | --- |"]
    rows += [f"| {k} | {v['value']:.3f} | {v['low']:.3f} - {v['high']:.3f} |" for k, v in r.items()]
    lines = [
        "## Decision threshold and score ranges",
        "",
        f"Threshold **{d['threshold']:.2f}** (lowest cost of mistakes on out-of-fold training "
        f"predictions; cost of a false positive {d['cost_false_positive']:g}, of a false "
        f"negative {d['cost_false_negative']:g}). Test scores at this threshold, with the "
        f"range from {meta['test_rows']} test products resampled 1,000 times:",
        "",
        *rows,
        "",
    ]
    if version:
        lines += [
            "## Release",
            "",
            f"- Version: **{version['version']}** - status **{version['status']}**",
            f"- Release gate: {version['gate']}",
            f"- SHA-256: `{version['sha256']}`",
            "",
        ]
    return lines
