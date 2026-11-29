"""Step: reviews table (second output, one row per review).

Each product row holds up to 8 reviews joined with commas:
    review_id = 'R3HX...,R2AJ...,R6AQ...'
    user_id   = 'AG3D...,AHMY...,AHCT...'

This step turns them into a long table:
    product_id | review_position | review_id | user_id | user_name

Only columns that always have the same number of items are split
(review_id, user_id). user_name is used only on rows where its count matches;
elsewhere it is left empty. Review titles and texts contain commas themselves,
so they cannot be split safely and stay in the product table.
"""

import pandas as pd

from . import StepResult


def split_list(series: pd.Series, separator: str) -> pd.Series:
    """'a, b,c' -> ['a', 'b', 'c']  (missing -> [])."""
    return series.fillna("").map(
        lambda text: [item.strip() for item in text.split(separator) if item.strip()])


def build_reviews(df: pd.DataFrame, key: str, split_columns: list[str],
                  optional_columns: list[str], separator: str = ",") -> tuple[pd.DataFrame, dict]:
    lists = {col: split_list(df[col], separator) for col in split_columns + optional_columns}
    lengths = lists[split_columns[0]].str.len()

    for col in split_columns[1:]:
        mismatch = int((lists[col].str.len() != lengths).sum())
        if mismatch:
            raise ValueError(f"{col} and {split_columns[0]} have different item counts "
                             f"in {mismatch} rows; they cannot be split together")

    aligned = {}
    for col in optional_columns:
        matches = lists[col].str.len() == lengths
        lists[col] = lists[col].where(matches, lengths.map(lambda n: [None] * n))
        aligned[col] = int(matches.sum())

    long = pd.DataFrame({key: df[key], **lists}).explode(split_columns + optional_columns)
    long = long.dropna(subset=[split_columns[0]])
    long.insert(1, "review_position", long.groupby(level=0).cumcount() + 1)
    long = long.reset_index(drop=True)

    before = len(long)
    long = long.drop_duplicates(subset=[key, split_columns[0]]).reset_index(drop=True)
    return long, {"aligned": aligned, "duplicates_removed": before - len(long)}


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    rule = cfg["reviews_table"]
    key, review_col = rule["key"], rule["split_columns"][0]
    reviews, info = build_reviews(df, key, rule["split_columns"],
                                  rule.get("optional_columns", []), rule["separator"])

    shared = reviews.groupby(review_col)[key].nunique()
    details = {
        "Products": f"{reviews[key].nunique():,}",
        "Reviews (rows)": f"{len(reviews):,}",
        "Unique review_id": f"{reviews[review_col].nunique():,}",
        "Unique users": f"{reviews['user_id'].nunique():,}" if "user_id" in reviews else "-",
        "Shared reviews": f"{int((shared > 1).sum()):,} review_id on more than 1 product",
        "Repeats removed": f"{info['duplicates_removed']:,} (same product + review_id)",
    }
    for col, n in info["aligned"].items():
        details[col] = f"filled on {n:,} of {len(df):,} products (count matched)"
    details["Columns"] = ", ".join(reviews.columns)
    return StepResult(reviews, details)
