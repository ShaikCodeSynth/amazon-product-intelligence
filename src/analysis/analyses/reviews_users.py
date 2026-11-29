"""Reviews and users: reviews per product, reviews per user, shared reviews."""

from .. import charts
from ..data_loader import AnalysisData
from . import AnalysisResult


def run(data: AnalysisData, cfg: dict) -> AnalysisResult:
    r = data.reviews

    per_product = r.groupby("product_id").size()
    per_product_dist = (per_product.value_counts().sort_index()
                        .rename_axis("reviews_in_data").reset_index(name="products"))

    unique_reviews = r.drop_duplicates("review_id")
    per_user = unique_reviews.groupby("user_id").size()
    per_user_dist = (per_user.value_counts().sort_index()
                     .rename_axis("reviews_per_user").reset_index(name="users"))
    repeat_users = (per_user > 1).sum()

    shared = r.groupby("review_id")["product_id"].nunique()
    shared_count = int((shared > 1).sum())

    # ---- chart -----------------------------------------------------------
    fig, ax = charts.new_figure("Reviews included per product",
                                "The dataset keeps up to 8 reviews per product")
    charts.bar(ax, per_product_dist["reviews_in_data"].astype(str),
               per_product_dist["products"], value_fmt="{:,.0f}")
    ax.set_xlabel("Reviews in data")
    ax.set_ylabel("Products")

    metrics = {
        "Review rows": f"{len(r):,}",
        "Unique reviews": f"{len(unique_reviews):,}",
        "Shared reviews": f"{shared_count:,} appear on 2+ products",
        "Unique reviewers": f"{per_user.size:,}",
        "Repeat reviewers": f"{repeat_users:,} ({repeat_users / per_user.size:.1%})",
        "Max per reviewer": f"{per_user.max()} reviews",
    }
    findings = [
        f"The {len(r):,} review rows contain {len(unique_reviews):,} unique reviews; "
        f"{shared_count:,} reviews are shown on more than one product (related listings).",
        f"Almost every reviewer appears once: only {repeat_users / per_user.size:.1%} of "
        f"{per_user.size:,} reviewers wrote more than one review.",
    ]
    return AnalysisResult("Reviews & users", metrics,
                          {"reviews_per_product": per_product_dist,
                           "reviews_per_user": per_user_dist},
                          {"reviews_per_product": fig}, findings)
