"""Pricing and discounts: price bands, discount levels, biggest discounts."""

import pandas as pd

from .. import charts
from ..data_loader import AnalysisData, add_bands
from . import AnalysisResult, inr, short


def price_band_table(products: pd.DataFrame, bands: dict) -> pd.DataFrame:
    """Products, share and average discount per price band."""
    band = add_bands(products["discounted_price"], bands["edges"], bands["labels"])
    table = (
        products.assign(price_band=band)
        .groupby("price_band", observed=False)
        .agg(
            products=("product_id", "count"),
            avg_discount_pct=("discount_percentage", "mean"),
            avg_rating=("rating", "mean"),
        )
        .reset_index()
    )
    table["share_pct"] = table["products"] / table["products"].sum() * 100
    return table.round(2)


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    p = data.products
    s = cfg["settings"]
    bands = price_band_table(p, s["price_bands"])

    savings = p["actual_price"] - p["discounted_price"]
    top = (
        p.assign(saving=savings)
        .nlargest(s["top_n"], "discount_percentage")[
            [
                "product_id",
                "product_name",
                "main_category",
                "actual_price",
                "discounted_price",
                "discount_percentage",
                "rating",
            ]
        ]
        .assign(product_name=lambda d: d["product_name"].map(short))
    )

    half_off = (p["discount_percentage"] >= 50).mean() * 100
    biggest_band = bands.loc[bands["products"].idxmax()]
    best_disc_band = bands.loc[bands["avg_discount_pct"].idxmax()]

    # ---- charts --------------------------------------------------------
    fig1, ax1 = charts.new_figure(
        "How big are the discounts?", f"Products by discount %, {len(p):,} products"
    )
    charts.histogram(ax1, p["discount_percentage"], bins=range(0, 101, 5), xlabel="Discount %")

    fig2, ax2 = charts.new_figure(
        "Average discount by price band", "Mean discount % of products in each discounted-price band"
    )
    charts.bar(ax2, bands["price_band"].astype(str), bands["avg_discount_pct"], value_fmt="{:.0f}%")
    ax2.set_ylabel("Average discount %")

    metrics = {
        "Median discount": f"{p['discount_percentage'].median():.0f}%",
        "50%+ discount": f"{half_off:.1f}% of products",
        "Average saving": inr(savings.mean()),
        "Largest band": f"{biggest_band['price_band']} ({biggest_band['share_pct']:.1f}%)",
        "Highest avg disc.": f"{best_disc_band['price_band']} ({best_disc_band['avg_discount_pct']:.0f}%)",
    }
    findings = [
        f"{half_off:.0f}% of products are discounted by half or more; the median "
        f"discount is {p['discount_percentage'].median():.0f}%.",
        f"Most products ({biggest_band['share_pct']:.0f}%) cost {biggest_band['price_band']} after discount.",
        f"The {best_disc_band['price_band']} band has the highest average discount "
        f"({best_disc_band['avg_discount_pct']:.0f}%).",
    ]
    return AnalysisResult(
        "Pricing & discounts",
        metrics,
        {"price_bands": bands, "top_discounts": top},
        {"discount_distribution": fig1, "discount_by_price_band": fig2},
        findings,
    )
