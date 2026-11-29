"""Predict one product from a form."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find app/common.py

from common import load_service_or_stop, page_setup  # noqa: E402
from src.deployment.schema import InputError  # noqa: E402

cfg = page_setup("Predict Product")
service = load_service_or_stop()
options = service.category_options()
limits = cfg["input_limits"]

st.title("Predict one product")
st.caption("Fill in the product details and the review titles, then press **Predict**.")

# Category selects sit outside the form so the lists react immediately
c1, c2 = st.columns(2)
main_category = c1.selectbox("Main category", options["main_category"],
                             index=options["main_category"].index("Electronics")
                             if "Electronics" in options["main_category"] else 0)
sub_category = c2.selectbox("Sub category", options["sub_category"])

with st.form("product"):
    c1, c2, c3 = st.columns(3)
    actual_price = c1.number_input("Actual price (₹)", min_value=float(limits["price_min"]),
                                   max_value=float(limits["price_max"]), value=1099.0, step=1.0)
    discounted_price = c2.number_input("Discounted price (₹)",
                                       min_value=float(limits["price_min"]),
                                       max_value=float(limits["price_max"]), value=399.0, step=1.0)
    rating_count = c3.number_input("Number of ratings", min_value=0,
                                   max_value=limits["rating_count_max"], value=5000, step=100,
                                   help="How many customers rated the product on Amazon")
    titles = st.text_area(
        "Review titles (one per line)",
        value="Excellent product\nGood quality\nValue for money\nWorks as expected",
        height=150,
        help="The short titles customers wrote above their reviews. The model learns most "
             "from these words.")
    c1, c2 = st.columns(2)
    review_text = c1.text_area(
        "Review texts (optional)", height=110,
        placeholder="e.g. Charging is fast and the cable feels sturdy...",
        help="The full reviews customers wrote. Optional, but improves the prediction.")
    description = c2.text_area(
        "Product description (optional)", height=110,
        placeholder="e.g. Fast charging USB-C cable, braided nylon, 1.5 m...",
        help="The seller's 'About this item' text. Optional, but improves the prediction.")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    lines = [t.strip() for t in titles.splitlines() if t.strip()]
    values = {
        "product_id": "form_input",
        "discounted_price": discounted_price,
        "actual_price": actual_price,
        "rating_count": int(rating_count),
        "reviews_in_data": len(lines),
        "main_category": main_category,
        "sub_category": sub_category,
        "review_title": ",".join(line.replace(",", " ") for line in lines),
        "review_content": review_text.strip(),
        "about_product": description.strip(),
    }
    try:
        result = service.predict_one(values)
    except InputError as err:
        st.error("Please fix the following:\n\n" + "\n".join(f"- {m}" for m in err.messages))
        st.stop()

    prob = result["prob_high_rating"]
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", ("⭐ " if result["prediction"] == "High rating" else "") +
              result["prediction"])
    c2.metric("Chance of a high rating", f"{prob:.0%}")
    c3.metric("Confidence", result["confidence"])
    st.progress(float(prob), text=f"{prob:.0%} likely to be rated "
                                  f"{service.metadata['goal'].split('>=')[1].strip()}+ stars")
    st.caption(f"Discount: {result['discount_percentage']:.0f}% · "
               f"{len(lines)} review title(s) used")

    words = result["words"]
    st.subheader("Words that influenced the prediction")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Towards high rating**")
        st.write(", ".join(words["high"]) if words["high"] else "_none found_")
    with c2:
        st.markdown("**Towards not high**")
        st.write(", ".join(words["not_high"]) if words["not_high"] else "_none found_")
    st.caption("Words the model learned from training reviews that appear in your titles.")
