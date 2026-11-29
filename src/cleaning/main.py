"""Entry point for the cleaning pipeline.

Run from the project folder (amazon_sales_dataset):
    python -m src.cleaning.main                 # full run
    python -m src.cleaning.main --dry-run       # run all steps, save nothing
    python -m src.cleaning.main --save-interim  # also save each step's result
    python -m src.cleaning.main --config path/to/other_config.yaml
"""

import argparse
import sys

from .config import DEFAULT_CONFIG, load_config
from .pipeline import ValidationError, run_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean the Amazon sales dataset.")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="path to the YAML config (default: config/cleaning_config.yaml)")
    parser.add_argument("--dry-run", action="store_true",
                        help="run every step but do not save any files")
    parser.add_argument("--save-interim", action="store_true",
                        help="save the result of every step to data/interim/")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.save_interim:
        cfg["pipeline"]["save_interim"] = True

    try:
        run_pipeline(cfg, dry_run=args.dry_run)
    except (ValidationError, FileNotFoundError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
