"""Ratings: distribution, and ratings by price band and discount band."""

import pandas as pd

from .. import charts
from ..data_loader import AnalysisData, add_bands
from . import AnalysisResult


def rating_by_band(products: pd.DataFrame, column: str, bands: dict,
                   name: str) -> pd.DataFrame:
    band = add_bands(products[column], bands["edges"], bands["labels"])
    return (products.assign(**{name: band})
            .groupby(name, observed=False)
            .agg(products=("product_id", "count"), avg_rating=("rating", "mean"),
                 median_rating=("rating", "median"))
            .reset_index()
            .round(2))


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    p = data.products
    s = cfg["settings"]
    by_price = rating_by_band(p, "discounted_price", s["price_bands"], "price_band")
    by_discount = rating_by_band(p, "discount_percentage", s["discount_bands"], "discount_band")

    distribution = (p["rating"].round(1).value_counts().sort_index()
                    .rename_axis("rating").reset_index(name="products"))
    high = (p["rating"] >= 4.0).mean() * 100
    low = (p["rating"] < 3.5).mean() * 100

    # ---- charts --------------------------------------------------------
    fig1, ax1 = charts.new_figure("How are products rated?",
                                  "Products by star rating (0.1-star bins)")
    edges = [round(1.95 + i * 0.1, 2) for i in range(32)]        # 1.95 ... 5.05
    charts.histogram(ax1, p["rating"], bins=edges, xlabel="Rating")
    ax1.set_xlim(max(1.9, p["rating"].min() - 0.15), 5.1)

    fig2, ax2 = charts.new_figure("Average rating by discount band",
                                  "Do bigger discounts come with better or worse ratings?")
    charts.bar(ax2, by_discount["discount_band"].astype(str), by_discount["avg_rating"],
               value_fmt="{:.2f}")
    ax2.set_ylim(0, 5)                  # bars start at 0 so differences are not exaggerated
    ax2.set_ylabel("Average rating (out of 5)")

    spread = by_discount["avg_rating"].max() - by_discount["avg_rating"].min()
    metrics = {
        "Average rating": f"{p['rating'].mean():.2f}",
        "Median rating": f"{p['rating'].median():.1f}",
        "Rated 4.0+": f"{high:.1f}% of products",
        "Rated below 3.5": f"{low:.1f}% of products",
        "Most common rating": f"{distribution.loc[distribution['products'].idxmax(), 'rating']}",
        "By discount band": " | ".join(f"{b}: {v:.2f}" for b, v in
                                       zip(by_discount["discount_band"], by_discount["avg_rating"])),
    }
    findings = [
        f"Ratings are high overall: {high:.0f}% of products have 4.0 stars or more, "
        f"only {low:.0f}% are below 3.5.",
        f"Average rating differs by just {spread:.2f} stars between discount bands, "
        f"so discount size says little about rating.",
    ]
    return AnalysisResult("Ratings", metrics,
                          {"rating_distribution": distribution, "rating_by_price_band": by_price,
                           "rating_by_discount_band": by_discount},
                          {"rating_distribution": fig1, "rating_by_discount_band": fig2},
                          findings)
