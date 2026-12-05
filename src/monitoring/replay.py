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

The public demo app calls seed_if_empty() once at start, so its Monitoring page
has data to show (see public_demo in config/deployment_config.yaml).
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
from .prediction_log import clear_log, log_predictions, new_request_id, read_log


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


def replay_all(cfg: dict, rows: int, days: int, price_factor: float = 1.0) -> dict[str, tuple[str, int]]:
    """Replay every mode that has a live model: {mode: (version, rows logged)}."""
    p = cfg["paths"]
    products = pd.read_parquet(p["products_file"])
    done = {}
    for mode in modes(load_modeling_config(p["modeling_config"])):
        try:
            service = PredictionService(
                p["models_dir"], p["modeling_config"], cfg["input_limits"], mode, p["prediction_log"]
            )
        except FileNotFoundError as err:
            print(f"{mode}: skipped ({err})", file=sys.stderr)
            continue
        done[mode] = (service.version, replay(service, products, rows, days, price_factor))
    return done


def seed_if_empty(cfg: dict, rows: int = 600, days: int = 7) -> int:
    """Fill an empty prediction log with replay traffic; returns the rows logged.

    The clean data is re-created from data/raw/amazon.csv first if it is missing
    (a fresh clone, e.g. on Streamlit Community Cloud, has only the raw file).
    """
    if not read_log(cfg["paths"]["prediction_log"]).empty:
        return 0
    if not cfg["paths"]["products_file"].exists():
        from ..cleaning.main import main as clean

        if clean([]) != 0:
            return 0
    return sum(n for _, n in replay_all(cfg, rows, days).values())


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
    for mode, (version, n) in replay_all(cfg, args.rows, args.days, args.price_factor).items():
        print(f"{mode}: logged {n:,} replay predictions with {version} (price factor {args.price_factor:g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
