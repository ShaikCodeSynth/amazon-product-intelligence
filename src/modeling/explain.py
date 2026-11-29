"""Explain the model: which features push a prediction towards 'high rating'.

  logistic regression -> signed weights (+ towards high, - towards not high)
  random forest       -> importance (how much each feature is used; no sign)
"""

import pandas as pd

from ..analysis import charts

PREFIXES = {"num__": "", "cat__": "category: "}


def readable(name: str, labels: dict[str, str] | None = None) -> str:
    """Turn scikit-learn feature names into plain labels:
        'txt_review_title__waste money'   -> 'word: waste money'
        'txt_review_content__works well'  -> 'review word: works well'  (label from config)
        'cat__main_category_Electronics'  -> 'category: Electronics'
    """
    if name.startswith("txt"):
        transformer, word = name.split("__", 1)
        column = transformer.removeprefix("txt").removeprefix("_")
        return f"{(labels or {}).get(column, 'word')}: {word}"
    for prefix, label in PREFIXES.items():
        if name.startswith(prefix):
            return label + name[len(prefix):].replace("main_category_", "")\
                .replace("sub_category_", "")
    return name


def text_labels(cfg: dict) -> dict[str, str]:
    """{column: label} for the text columns in the modeling config."""
    from .features.build_features import text_specs
    return {s["column"]: s.get("label", "word") for s in text_specs(cfg)}


def feature_weights(model, labels: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per feature with its weight (logistic) or importance (forest)."""
    names = [readable(n, labels)
             for n in model.named_steps["features"].get_feature_names_out()]
    clf = model.named_steps["model"]
    if hasattr(clf, "coef_"):
        values, kind = clf.coef_[0], "weight"
    elif hasattr(clf, "feature_importances_"):
        values, kind = clf.feature_importances_, "importance"
    else:
        raise ValueError(f"{type(clf).__name__} has no weights or importances")
    table = pd.DataFrame({"feature": names, kind: values})
    return table.reindex(table[kind].abs().sort_values(ascending=False).index) \
        .reset_index(drop=True)


def weights_figure(table: pd.DataFrame, model_label: str, top_n: int):
    kind = table.columns[1]
    # Largest effects, drawn bottom-to-top by value: strongest 'high' at the top,
    # strongest 'not high' at the bottom
    top = table.head(top_n).sort_values(kind).reset_index(drop=True)
    if kind == "weight":
        title = f"What pushes a prediction to 'high rating' - {model_label}"
        subtitle = "Blue = towards high rating, red = towards not high (largest weights)"
    else:
        title = f"Most important features - {model_label}"
        subtitle = "How much each feature is used by the trees (no direction)"
    fig, ax = charts.new_figure(title, subtitle, height=6)
    charts.signed_bar(ax, top["feature"], top[kind], signed=(kind == "weight"))
    ax.set_xlabel("Weight" if kind == "weight" else "Importance")
    return fig
