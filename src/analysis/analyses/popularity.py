"""Popularity: most-rated products and how concentrated popularity is.

rating_count (number of ratings on Amazon) is used as the popularity measure;
the dataset has no sales numbers.
"""

import pandas as pd

from .. import charts
from ..data_loader import AnalysisData
from . import AnalysisResult, short


def top_share(counts: pd.Series, fraction: float) -> float:
    """Share (%) of all ratings held by the top `fraction` of products."""
    ordered = counts.sort_values(ascending=False)
    n = max(1, round(len(ordered) * fraction))
    return ordered.head(n).sum() / ordered.sum() * 100


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    p = data.products
    top_n = cfg["settings"]["top_n"]
    counts = p["rating_count"].astype("float64")

    top = (p.nlargest(top_n, "rating_count")
           [["product_id", "product_name", "main_category", "discounted_price",
             "rating", "rating_count"]]
           .assign(product_name=lambda d: d["product_name"].map(short))
           .reset_index(drop=True))
    share_10 = top_share(counts, 0.10)
    share_1 = top_share(counts, 0.01)
    # Colour/size variants are separate products but share one rating count
    shared_counts = int(top["rating_count"].duplicated(keep=False).sum())

    # ---- chart -----------------------------------------------------------
    fig, ax = charts.new_figure(f"Top {top_n} most-rated products",
                                "Number of ratings on Amazon. Variants of one product "
                                "(colour, size) share the same count", height=5.2)
    charts.bar(ax, top["product_name"].map(lambda t: short(t, 40)), top["rating_count"],
               horizontal=True, value_fmt="{:,.0f}")
    ax.set_xlabel("Ratings")

    leader = top.iloc[0]
    metrics = {
        "Median ratings": f"{counts.median():,.0f} per product",
        "Most rated": f"{short(leader['product_name'], 40)} ({leader['rating_count']:,})",
        "Top 1% share": f"{share_1:.1f}% of all ratings",
        "Top 10% share": f"{share_10:.1f}% of all ratings",
        "Top categories": ", ".join(top["main_category"].value_counts().index[:2]),
        "Shared counts": f"{shared_counts} of top {top_n} share a count with a variant",
    }
    findings = [
        f"Popularity is concentrated: the top 10% of products hold {share_10:.0f}% of all "
        f"ratings, the top 1% alone {share_1:.0f}%.",
        f"The most-rated product is \"{short(leader['product_name'], 60)}\" with "
        f"{leader['rating_count']:,} ratings; the median product has {counts.median():,.0f}.",
        f"{shared_counts} of the top {top_n} are colour/size variants that share one rating "
        f"count, so the same ratings are counted on several listings.",
    ]
    return AnalysisResult("Popularity", metrics, {"top_rated_products": top},
                          {"top_rated_products": fig}, findings)
