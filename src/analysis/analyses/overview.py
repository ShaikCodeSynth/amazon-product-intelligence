"""Overview: the key numbers of the clean dataset."""

import pandas as pd

from ..data_loader import AnalysisData
from . import AnalysisResult, inr


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    p, r = data.products, data.reviews

    kpis = {
        "Products": len(p),
        "Main categories": p["main_category"].nunique(),
        "Sub categories": p["sub_category"].nunique(),
        "Median price": p["discounted_price"].median(),
        "Average price": p["discounted_price"].mean(),
        "Median discount %": p["discount_percentage"].median(),
        "Average rating": p["rating"].mean(),
        "Total ratings": int(p["rating_count"].sum()),
        "Reviews in data": len(r),
        "Unique reviewers": r["user_id"].nunique(),
    }
    table = pd.DataFrame({"metric": list(kpis), "value": list(kpis.values())})

    metrics = {
        "Products": f"{kpis['Products']:,}",
        "Categories": f"{kpis['Main categories']} main | {kpis['Sub categories']} sub",
        "Price (median)": f"{inr(kpis['Median price'])} | average {inr(kpis['Average price'])}",
        "Discount (median)": f"{kpis['Median discount %']:.0f}%",
        "Rating (average)": f"{kpis['Average rating']:.2f} / 5",
        "Total ratings": f"{kpis['Total ratings']:,}",
        "Reviews in data": f"{kpis['Reviews in data']:,} by "
                           f"{kpis['Unique reviewers']:,} reviewers",
    }
    findings = [
        f"The clean dataset has {kpis['Products']:,} products in "
        f"{kpis['Main categories']} main categories.",
        f"The typical (median) product costs {inr(kpis['Median price'])}; the average is "
        f"{inr(kpis['Average price'])}, pulled up by a few expensive products.",
        f"Products are discounted by {kpis['Median discount %']:.0f}% (median) and rated "
        f"{kpis['Average rating']:.2f} out of 5 on average.",
    ]
    return AnalysisResult("Overview", metrics, {"overview_kpis": table}, {}, findings)
