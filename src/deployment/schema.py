"""Input rules for the app: what a product needs, and clear messages when it is wrong.

Accepted input (one product from the form, or many rows from a CSV):
    discounted_price   number, e.g. 399 or "₹399"
    actual_price       number >= discounted_price
    discount_percentage optional - calculated from the prices if missing
    rating_count       whole number >= 0, e.g. 24269 or "24,269"
    reviews_in_data    whole number, reviews included (titles below)
    main_category      text
    sub_category       text
    review_title       review titles, separated by commas
    review_content     optional - full review texts (improves the prediction)
    about_product      optional - product description (improves the prediction)
    product_id         optional - created if missing

The new_listing model needs only the prices and categories (and reads the
description if given); required_columns(inputs) gives the list per model.
"""

import pandas as pd

REQUIRED = [
    "discounted_price",
    "actual_price",
    "rating_count",
    "reviews_in_data",
    "main_category",
    "sub_category",
    "review_title",
]
OPTIONAL_TEXT = ["review_content", "about_product"]
NUMERIC = ["discounted_price", "actual_price", "discount_percentage", "rating_count", "reviews_in_data"]
TEXT = ["main_category", "sub_category", "review_title", *OPTIONAL_TEXT]
ALWAYS = ["discounted_price", "actual_price", "main_category", "sub_category"]


def required_columns(inputs: list[str] | None = None) -> list[str]:
    """Columns a model needs: always prices + categories, plus the review columns it uses."""
    if inputs is None:
        return list(REQUIRED)
    return [c for c in REQUIRED if c in ALWAYS or c in inputs]


class InputError(ValueError):
    """Input that cannot be used; `messages` lists every problem found."""

    def __init__(self, messages: list[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


def _to_number(series: pd.Series) -> pd.Series:
    """'₹1,099' -> 1099.0, '64%' -> 64.0, '' -> NaN."""
    text = series.astype("string").str.replace(r"[₹,%\s]", "", regex=True)
    return pd.to_numeric(text.replace("", pd.NA), errors="coerce")


def validate_frame(
    df: pd.DataFrame, limits: dict, required: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (valid rows, problems). Problems has one row per issue: row, column, message.
    Raises InputError if required columns are missing (nothing can be checked then).
    Columns outside `required` (default: all of REQUIRED) are optional and not checked."""
    required = list(REQUIRED) if required is None else required
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise InputError([f"Missing column(s): {', '.join(missing)}"])

    data = df.copy().reset_index(drop=True)
    if "product_id" not in data.columns:
        data["product_id"] = [f"row_{i + 1}" for i in range(len(data))]
    data["product_id"] = data["product_id"].astype("string").fillna("").str.strip()
    data.loc[data["product_id"] == "", "product_id"] = [
        f"row_{i + 1}" for i in data.index[data["product_id"] == ""]
    ]

    for col in NUMERIC:
        if col in data.columns:
            data[col] = _to_number(data[col])
    for col in [*OPTIONAL_TEXT, "review_title"]:  # optional text -> empty when missing
        if col not in data.columns:
            data[col] = ""
    for col in ("rating_count", "reviews_in_data"):  # optional numbers -> missing
        if col not in data.columns:
            data[col] = pd.NA
    for col in TEXT:
        data[col] = data[col].astype("string").fillna("").str.strip()

    if "discount_percentage" not in data.columns:
        data["discount_percentage"] = pd.NA
    calc = ((1 - data["discounted_price"] / data["actual_price"]) * 100).round()
    data["discount_percentage"] = data["discount_percentage"].fillna(calc)

    problems = []

    def check(mask: pd.Series, column: str, message: str) -> None:
        for row in data.index[mask.fillna(False).astype(bool)]:
            problems.append(
                {
                    "row": row + 1,
                    "product_id": data.at[row, "product_id"],
                    "column": column,
                    "message": message,
                }
            )

    lo, hi = limits["price_min"], limits["price_max"]
    for col in ("discounted_price", "actual_price"):
        label = col.replace("_", " ")
        check(data[col].isna(), col, f"{label} must be a number")
        check((data[col] < lo) | (data[col] > hi), col, f"{label} must be between ₹{lo:,} and ₹{hi:,}")
    price_order_bad = (data["discounted_price"] > data["actual_price"]).fillna(False)
    check(price_order_bad, "discounted_price", "discounted price cannot be higher than actual price")
    # A price problem already explains a wrong calculated discount - report it only once
    price_problem = price_order_bad | data["discounted_price"].isna() | data["actual_price"].isna()
    check(
        (
            data["discount_percentage"].isna()
            | (data["discount_percentage"] < 0)
            | (data["discount_percentage"] > 100)
        )
        & ~price_problem,
        "discount_percentage",
        "discount must be between 0 and 100%",
    )
    if "rating_count" in required:
        check(
            data["rating_count"].isna()
            | (data["rating_count"] < 0)
            | (data["rating_count"] > limits["rating_count_max"])
            | (data["rating_count"] % 1 != 0),
            "rating_count",
            f"rating count must be a whole number from 0 to {limits['rating_count_max']:,}",
        )
    if "reviews_in_data" in required:
        check(
            data["reviews_in_data"].isna()
            | (data["reviews_in_data"] < 0)
            | (data["reviews_in_data"] > limits["reviews_max"])
            | (data["reviews_in_data"] % 1 != 0),
            "reviews_in_data",
            f"number of reviews must be a whole number from 0 to {limits['reviews_max']}",
        )
    for col in ("main_category", "sub_category"):
        check(data[col] == "", col, f"{col.replace('_', ' ')} is required")
    if "review_title" in required:
        check(
            data["review_title"] == "",
            "review_title",
            "at least one review title is required (the model learns from them)",
        )
    check(
        data["review_title"].str.len() > limits["title_max_chars"],
        "review_title",
        f"review titles are longer than {limits['title_max_chars']:,} characters",
    )

    problem_table = pd.DataFrame(problems, columns=["row", "product_id", "column", "message"])
    bad_rows = set(problem_table["row"] - 1)
    valid = data[~data.index.isin(bad_rows)].copy()
    for col in ("rating_count", "reviews_in_data"):
        valid[col] = valid[col].astype("Int64")
    return valid.reset_index(drop=True), problem_table


def validate_product(values: dict, limits: dict, required: list[str] | None = None) -> pd.DataFrame:
    """One product (e.g. from the form). Raises InputError with every problem."""
    valid, problems = validate_frame(pd.DataFrame([values]), limits, required)
    if len(problems):
        raise InputError(problems["message"].tolist())
    return valid
