"""Create data/samples/sample_products.csv - example input for the Batch page.

Takes random products from the clean data, keeps only the input columns
(no rating, so it looks like new products), and adds 2 broken rows to show
how the app reports bad input.

Run from the project folder:
    python -m src.deployment.sample_data
"""

import pandas as pd

from .config import load_config
from .schema import OPTIONAL_TEXT, REQUIRED

COLUMNS = ["product_id", "product_name", *REQUIRED, "discount_percentage", *OPTIONAL_TEXT]


def make_sample(products: pd.DataFrame, rows: int, seed: int = 7) -> pd.DataFrame:
    sample = products.sample(n=min(rows, len(products)), random_state=seed)[COLUMNS].copy()
    sample["product_name"] = sample["product_name"].str.slice(0, 80)
    broken = sample.head(2).copy()
    broken["product_id"] = ["BROKEN_1", "BROKEN_2"]
    broken.iloc[0, broken.columns.get_loc("discounted_price")] = \
        broken.iloc[0]["actual_price"] * 2                    # higher than actual price
    broken.iloc[1, broken.columns.get_loc("review_title")] = ""    # no review titles
    return pd.concat([sample, broken], ignore_index=True)


def main() -> None:
    cfg = load_config()
    products = pd.read_parquet(cfg["paths"]["products_file"])
    sample = make_sample(products, cfg.get("sample_rows", 20))
    path = cfg["paths"]["sample_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(sample)} rows (incl. 2 broken examples) to {path}")


if __name__ == "__main__":
    main()
