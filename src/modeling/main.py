"""Entry point for the modeling pipeline.

Run from the project folder (amazon_sales_dataset):
    python -m src.modeling.main                              # all models, both modes
    python -m src.modeling.main --mode new_listing           # one mode only
    python -m src.modeling.main --models logistic_regression
    python -m src.modeling.main --threshold 4.0              # other definition of 'high'
    python -m src.modeling.main --config path/to/other_config.yaml
"""

import argparse
import sys

from .config import DEFAULT_CONFIG, load_config, modes
from .estimators import ESTIMATORS
from .pipeline import run_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train models that predict a high rating.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="path to the YAML config (default: config/modeling_config.yaml)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(ESTIMATORS),
        metavar="NAME",
        help=f"models to train (baseline is always added): {', '.join(ESTIMATORS)}",
    )
    parser.add_argument(
        "--mode", default="all", help="model mode from the config (reviewed, new_listing) or 'all'"
    )
    parser.add_argument("--threshold", type=float, help="rating at or above which a product counts as 'high'")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.threshold is not None:
        cfg["target"]["threshold"] = args.threshold
    selected = modes(cfg) if args.mode == "all" else [args.mode]
    try:
        for mode in selected:
            run_pipeline(cfg, model_names=args.models, mode=mode)
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
