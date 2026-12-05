"""Simulated traffic: send products from the clean data through the live models.

There are no real users yet, so the Monitoring page would stay empty. This
sends products through the same service the app uses and logs them with
source='replay' (so they never mix with real predictions), spread over the
last few days. Products are drawn (with replacement) from the version's
held-out test products, which the live model never saw - replaying training
products would make the scores look over-confident and raise a false alarm.
--price-factor scales all prices, to see drift being detected.

Run from the project folder:
    python -m src.monitoring.replay                       # 600 predictions per mode, 7 days
    python -m src.monitoring.replay --rows 500 --days 14
    python -m src.monitoring.replay --price-factor 1.8    # simulate a price rise -> drift
    python -m src.monitoring.replay --clear               # delete all replay rows
"""

import argparse
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ..deployment.config import load_config
from ..deployment.schema import validate_frame
from ..deployment.service import PredictionService
from ..modeling.config import load_config as load_modeling_config
from ..modeling.config import modes
from .prediction_log import clear_log, log_predictions, new_request_id


def replay(
    service: PredictionService,
    products: pd.DataFrame,
    rows: int,
    days: int,
    price_factor: float = 1.0,
    seed: int = 0,
) -> int:
    """Log `rows` held-out products as daily batches over the last `days` days."""
    rng = np.random.default_rng(seed)
    holdout = (service.reference or {}).get("holdout_ids")
    pool = products[products["product_id"].isin(holdout)] if holdout else products
    sample = pool.sample(n=rows, replace=True, random_state=seed).copy()
    for col in ("discounted_price", "actual_price"):
        sample[col] = (sample[col] * price_factor).round()
    valid, _ = validate_frame(sample, service.limits, service.required)
    day_of = rng.integers(0, days, len(valid))
    logged = 0
    for d in range(days):
        batch = valid[day_of == d].reset_index(drop=True)
        if batch.empty:
            continue
        started = time.perf_counter()
        result = service._predict_valid(batch)
        when = (datetime.now() - timedelta(days=days - 1 - d)).isoformat(timespec="seconds")
        logged += log_predictions(
            service.log_file,
            batch[service.inputs],
            result,
            request_id=new_request_id(),
            source="replay",
            mode=service.mode,
            model_version=service.version,
            threshold=service.threshold,
            latency_ms=(time.perf_counter() - started) * 1000,
            logged_at=when,
        )
    return logged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send simulated traffic through the live models.")
    parser.add_argument("--rows", type=int, default=600, help="predictions per mode")
    parser.add_argument("--days", type=int, default=7, help="spread over this many days")
    parser.add_argument("--price-factor", type=float, default=1.0, help="multiply all prices")
    parser.add_argument("--clear", action="store_true", help="delete all replay rows and stop")
    args = parser.parse_args(argv)

    cfg = load_config()
    p = cfg["paths"]
    if args.clear:
        print(f"Deleted {clear_log(p['prediction_log'], source='replay'):,} replay rows")
        return 0
    products = pd.read_parquet(p["products_file"])
    for mode in modes(load_modeling_config(p["modeling_config"])):
        try:
            service = PredictionService(
                p["models_dir"], p["modeling_config"], cfg["input_limits"], mode, p["prediction_log"]
            )
        except FileNotFoundError as err:
            print(f"{mode}: skipped ({err})", file=sys.stderr)
            continue
        n = replay(service, products, args.rows, args.days, args.price_factor)
        print(
            f"{mode}: logged {n:,} replay predictions with {service.version} "
            f"(price factor {args.price_factor:g})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
