"""Correlations: how price, discount, rating and popularity relate.

Spearman correlation (rank based) is the default, because prices and
rating counts are very skewed. -1 = opposite, 0 = no relation, +1 = together.
"""

import pandas as pd

from .. import charts
from ..data_loader import AnalysisData
from . import AnalysisResult

STRENGTH = [(0.7, "strong"), (0.4, "moderate"), (0.2, "weak"), (0.0, "no clear")]


def strength(value: float) -> str:
    return next(label for limit, label in STRENGTH if abs(value) >= limit)


def strongest_pairs(matrix: pd.DataFrame) -> pd.DataFrame:
    """Every column pair once, sorted by absolute correlation."""
    cols = list(matrix.columns)
    rows = [(a, b, matrix.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]]
    pairs = pd.DataFrame(rows, columns=["column_a", "column_b", "correlation"])
    pairs["strength"] = pairs["correlation"].map(strength)
    return pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index) \
        .reset_index(drop=True).round(3)


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    s = cfg["settings"]
    cols, method = s["correlation_columns"], s["correlation_method"]
    values = data.products[cols].astype("float64")
    matrix = values.corr(method=method).round(3)
    pairs = strongest_pairs(matrix)

    fig, ax = charts.new_figure(f"How the numbers relate ({method.title()} correlation)",
                                "-1 = move in opposite directions, 0 = no relation, "
                                "+1 = move together", height=6)
    charts.heatmap(ax, matrix.values, cols)

    # The two prices are related by definition; report the most interesting other pair too
    real = pairs[~((pairs["column_a"] == "discounted_price") &
                   (pairs["column_b"] == "actual_price"))]
    top = real.iloc[0]
    price_rating = matrix.loc["discounted_price", "rating"]
    disc_rating = matrix.loc["discount_percentage", "rating"]

    metrics = {
        "Method": method,
        "Price vs price": f"{matrix.loc['discounted_price', 'actual_price']:.2f} (by definition)",
        "Strongest other": f"{top['column_a']} vs {top['column_b']} "
                           f"({top['correlation']:.2f}, {top['strength']})",
        "Price vs rating": f"{price_rating:.2f} ({strength(price_rating)})",
        "Discount vs rating": f"{disc_rating:.2f} ({strength(disc_rating)})",
    }
    findings = [
        f"Apart from the two prices, the strongest relation is {top['column_a']} vs "
        f"{top['column_b']} ({top['correlation']:.2f}, {top['strength']}).",
        f"Price and rating show {strength(price_rating)} relation ({price_rating:.2f}); "
        f"discount and rating {strength(disc_rating)} relation ({disc_rating:.2f}).",
        "Correlation shows association only, not cause.",
    ]
    return AnalysisResult("Correlations", metrics,
                          {"correlation_matrix": matrix.reset_index(names="column"),
                           "correlation_pairs": pairs},
                          {"correlation_heatmap": fig}, findings)
