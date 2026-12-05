"""Entry point for the analysis pipeline.

Run from the project folder (amazon_sales_dataset):
    python -m src.analysis.main                          # all analyses
    python -m src.analysis.main --only ratings categories
    python -m src.analysis.main --exclude-outliers
    python -m src.analysis.main --config path/to/other_config.yaml
"""

import argparse
import sys

from .config import DEFAULT_CONFIG, load_config
from .pipeline import ANALYSES, run_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyse the clean Amazon sales data.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="path to the YAML config (default: config/analysis_config.yaml)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(ANALYSES),
        metavar="NAME",
        help=f"run only these analyses: {', '.join(ANALYSES)}",
    )
    parser.add_argument(
        "--exclude-outliers", action="store_true", help="drop rows flagged as outliers before analysing"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.exclude_outliers:
        cfg["settings"]["exclude_outliers"] = True

    try:
        run_pipeline(cfg, only=args.only)
    except (FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
