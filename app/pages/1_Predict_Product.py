"""Predict one product from a form. The fields follow the chosen model mode."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find app/common.py

from common import get_modes, load_service_or_stop, mode_picker, page_setup  # noqa: E402

from src.deployment.schema import InputError  # noqa: E402

cfg = page_setup("Predict Product")
mode = mode_picker()
service = load_service_or_stop(mode)
options = service.category_options()
limits = cfg["input_limits"]
reviewed = service.uses("review_title")

st.title("Predict one product")
st.caption(
    f"Model: **{get_modes()[mode]}** · version `{service.version}` · threshold "
    f"{service.threshold:.2f}. Change the model in the sidebar."
)

# Category selects sit outside the form so the lists react immediately
c1, c2 = st.columns(2)
main_category = c1.selectbox(
    "Main category",
    options["main_category"],
    index=options["main_category"].index("Electronics") if "Electronics" in options["main_category"] else 0,
)
sub_category = c2.selectbox("Sub category", options["sub_category"])

with st.form("product"):
    c1, c2, c3 = st.columns(3)
    actual_price = c1.number_input(
        "Actual price (₹)",
        min_value=float(limits["price_min"]),
        max_value=float(limits["price_max"]),
        value=1099.0,
        step=1.0,
    )
    discounted_price = c2.number_input(
        "Discounted price (₹)",
        min_value=float(limits["price_min"]),
        max_value=float(limits["price_max"]),
        value=399.0,
        step=1.0,
    )
    rating_count, titles, review_text = 0, "", ""
    if reviewed:
        rating_count = c3.number_input(
            "Number of ratings",
            min_value=0,
            max_value=limits["rating_count_max"],
            value=5000,
            step=100,
            help="How many customers rated the product on Amazon",
        )
        titles = st.text_area(
            "Review titles (one per line)",
            value="Excellent product\nGood quality\nValue for money\nWorks as expected",
            height=150,
            help="The short titles customers wrote above their reviews.",
        )
    c1, c2 = st.columns(2)
    if reviewed:
        review_text = c1.text_area(
            "Review texts (optional)",
            height=110,
            placeholder="e.g. Charging is fast and the cable feels sturdy...",
            help="The full reviews customers wrote. Optional, but improves the prediction.",
        )
    description = (c2 if reviewed else c1).text_area(
        "Product description (optional)",
        height=110,
        placeholder="e.g. Fast charging USB-C cable, braided nylon, 1.5 m...",
        help="The seller's 'About this item' text. Optional, but improves the prediction.",
    )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    lines = [t.strip() for t in titles.splitlines() if t.strip()]
    values = {
        "product_id": "form_input",
        "discounted_price": discounted_price,
        "actual_price": actual_price,
        "main_category": main_category,
        "sub_category": sub_category,
        "about_product": description.strip(),
    }
    if reviewed:
        values |= {
            "rating_count": int(rating_count),
            "reviews_in_data": len(lines),
            "review_title": ",".join(line.replace(",", " ") for line in lines),
            "review_content": review_text.strip(),
        }
    try:
        result = service.predict_one(values)
    except InputError as err:
        st.error("Please fix the following:\n\n" + "\n".join(f"- {m}" for m in err.messages))
        st.stop()

    prob = result["prob_high_rating"]
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", ("⭐ " if result["prediction"] == "High rating" else "") + result["prediction"])
    c2.metric("Chance of a high rating", f"{prob:.0%}")
    c3.metric(
        "Confidence",
        result["confidence"],
        help=f"Distance of {prob:.0%} from the threshold {service.threshold:.0%}.",
    )
    st.progress(
        float(prob),
        text=f"{prob:.0%} likely to be rated "
        f"{service.metadata['goal'].split('>=')[1].strip()}+ stars "
        f"(called 'high' from {service.threshold:.0%})",
    )
    st.caption(
        f"Discount: {result['discount_percentage']:.0f}% · request "
        f"`{result['request_id']}` · model `{result['model_version']}` · logged for "
        "monitoring"
    )

    st.subheader("What pushed this prediction")
    push = result["contributions"]
    if push.empty:
        st.write("_This model type gives no per-feature explanation._")
    else:
        top = float(push["push"].abs().max())
        st.dataframe(
            push.assign(
                direction=["towards high" if v > 0 else "towards not high" for v in push["push"]],
                strength=push["push"].abs() / top,
            ),
            hide_index=True,
            width="stretch",
            column_order=["feature", "direction", "strength"],
            column_config={
                "strength": st.column_config.ProgressColumn(
                    "Strength", min_value=0.0, max_value=1.0, format=" "
                )
            },
        )
        st.caption(
            "Feature value × the weight the model learned. Numbers are compared with "
            "the average training product, so a typical price pushes little."
        )
    if reviewed and (result["words"]["high"] or result["words"]["not_high"]):
        c1, c2 = st.columns(2)
        c1.markdown("**Title words towards high:** " + (", ".join(result["words"]["high"]) or "_none_"))
        c2.markdown(
            "**Title words towards not high:** " + (", ".join(result["words"]["not_high"]) or "_none_")
        )
