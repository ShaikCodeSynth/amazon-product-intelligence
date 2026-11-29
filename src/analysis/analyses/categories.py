"""Categories: products, prices, discounts and ratings per category."""

import pandas as pd

from .. import charts
from ..data_loader import AnalysisData
from . import AnalysisResult, inr


def category_table(products: pd.DataFrame, column: str) -> pd.DataFrame:
    table = (products.groupby(column)
             .agg(products=("product_id", "count"),
                  median_price=("discounted_price", "median"),
                  avg_discount_pct=("discount_percentage", "mean"),
                  avg_rating=("rating", "mean"),
                  total_ratings=("rating_count", "sum"))
             .sort_values("products", ascending=False)
             .reset_index())
    table["share_pct"] = table["products"] / table["products"].sum() * 100
    return table.round(2)


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    p = data.products
    top_n = cfg["settings"]["top_n"]
    min_n = cfg["settings"].get("min_category_products", 10)
    main = category_table(p, "main_category")
    sub = category_table(p, "sub_category").head(top_n)

    # Averages are only compared for categories with enough products
    reliable = main[main["products"] >= min_n]
    small = main[main["products"] < min_n]
    top3_share = main["share_pct"].head(3).sum()
    by_disc = reliable.sort_values("avg_discount_pct", ascending=False)
    by_rating = reliable.sort_values("avg_rating", ascending=False)

    # ---- charts --------------------------------------------------------
    fig1, ax1 = charts.new_figure("Products per main category",
                                  f"{len(p):,} products in {len(main)} main categories",
                                  height=4.8)
    charts.bar(ax1, main["main_category"], main["products"], horizontal=True,
               value_fmt="{:,.0f}")
    ax1.set_xlabel("Products")

    fig2, ax2 = charts.new_figure("Average discount per main category",
                                  f"Mean discount %, categories with {min_n}+ products "
                                  f"({len(small)} smaller categories left out)",
                                  height=3.6)
    charts.bar(ax2, by_disc["main_category"], by_disc["avg_discount_pct"], horizontal=True,
               value_fmt="{:.0f}%")
    ax2.set_xlabel("Average discount %")

    best, worst = by_disc.iloc[0], by_disc.iloc[-1]
    metrics = {
        "Main categories": len(main),
        "Top 3 share": f"{top3_share:.1f}% ({', '.join(main['main_category'].head(3))})",
        "Most discounted": f"{best['main_category']} ({best['avg_discount_pct']:.0f}%)",
        "Least discounted": f"{worst['main_category']} ({worst['avg_discount_pct']:.0f}%)",
        "Best rated": f"{by_rating.iloc[0]['main_category']} "
                      f"({by_rating.iloc[0]['avg_rating']:.2f})",
        "Small categories": f"{len(small)} with < {min_n} products "
                            f"({int(small['products'].sum())} products, left out of averages)",
        "Most expensive": f"{reliable.loc[reliable['median_price'].idxmax(), 'main_category']} "
                          f"(median {inr(reliable['median_price'].max())})",
    }
    findings = [
        f"Three categories make up {top3_share:.0f}% of all products: "
        f"{', '.join(main['main_category'].head(3))}.",
        f"Among categories with {min_n}+ products, {best['main_category']} has the deepest "
        f"discounts ({best['avg_discount_pct']:.0f}% on average) and {worst['main_category']} "
        f"the smallest ({worst['avg_discount_pct']:.0f}%).",
        f"{by_rating.iloc[0]['main_category']} is rated highest "
        f"({by_rating.iloc[0]['avg_rating']:.2f}); {len(small)} small categories "
        f"({int(small['products'].sum())} products) are too small to compare.",
    ]
    return AnalysisResult("Categories", metrics,
                          {"main_categories": main, "top_sub_categories": sub},
                          {"products_per_category": fig1, "discount_per_category": fig2},
                          findings)
