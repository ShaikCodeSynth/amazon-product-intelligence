"""The cleaning pipeline: runs every step in order, logs it and builds the report.

Order (and why):
    1. text_cleaning    - tidy text, find placeholders before anything else
    2. type_conversion  - real numbers are needed to pick the best duplicate
    3. duplicates       - keep 1 row per product (highest rating_count)
    4. missing_values   - handle what is still missing after de-duplication
    5. category_split   - split the category path into columns
    6. review_text      - remove image links from reviews, count reviews
    7. outlier_flags    - flag (not remove) extreme values
    8. validation       - quality rules; bad rows go to quarantine
    9. reviews          - second output: one row per review (from valid products only)
"""

import time
from pathlib import Path
from typing import Callable

import pandas as pd

from . import data_io
from .config import PROJECT_DIR
from .logger import blank_line, get_logger, kv
from .report import CleaningReport, StepRecord
from .steps import StepResult, category_split, duplicates, missing_values, \
    outlier_flags, review_text, reviews, text_cleaning, type_conversion
from .validation import validate

STEPS: list[tuple[str, Callable[[pd.DataFrame, dict], StepResult]]] = [
    ("TEXT CLEANING", text_cleaning.run),
    ("TYPE CONVERSION", type_conversion.run),
    ("REMOVE DUPLICATES", duplicates.run),
    ("MISSING VALUES", missing_values.run),
    ("CATEGORY SPLIT", category_split.run),
    ("REVIEW TEXT", review_text.run),
    ("OUTLIER FLAGS", outlier_flags.run),
]


class ValidationError(Exception):
    """Raised when a dataset-level rule fails (e.g. duplicate product_id)."""


def _rel(path: Path) -> str:
    """Show paths relative to the project folder in the log."""
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def run_pipeline(cfg: dict, dry_run: bool = False) -> pd.DataFrame:
    paths = cfg["paths"]
    log = get_logger(paths["log_file"])
    report = CleaningReport(input_file=_rel(paths["raw_file"]),
                            output_file=_rel(paths["processed_file"]),
                            reviews_file=_rel(paths["reviews_file"]),
                            quarantine_file=_rel(paths["quarantine_file"]))
    start = time.perf_counter()
    quarantine_parts: list[pd.DataFrame] = []

    # ---- Load ---------------------------------------------------------
    log.info("CLEANING PIPELINE STARTED")
    kv(log, "Config file", _rel(cfg["config_file"]))
    kv(log, "Source file", _rel(paths["raw_file"]))
    df = data_io.load_raw(paths["raw_file"])
    kv(log, "Dataset shape", f"{df.shape[0]:,} rows × {df.shape[1]} columns")
    kv(log, "Mode", "dry run (nothing saved)" if dry_run else "full run")
    blank_line(log)

    # ---- Cleaning steps -------------------------------------------------
    for number, (name, step) in enumerate(STEPS, start=1):
        tag = f"STEP {number:02}: {name}"
        log.info(f"{tag} STARTED")
        t0 = time.perf_counter()
        rows_before = len(df)

        result = step(df, cfg)
        df = result.df
        if result.quarantined is not None:
            quarantine_parts.append(result.quarantined.assign(quarantine_step=name))

        for key, value in result.details.items():
            kv(log, key, value)
        secs = time.perf_counter() - t0
        log.info(f"{tag} COMPLETED | Rows: {rows_before:,} -> {len(df):,} | "
                 f"Duration: {secs:.2f} sec")
        blank_line(log)
        report.add_step(StepRecord(name, rows_before, len(df), round(secs, 3),
                                   {k.strip(): v for k, v in result.details.items()}))

        if cfg["pipeline"].get("save_interim") and not dry_run:
            slug = name.lower().replace(" ", "_")
            data_io.save_parquet(df, paths["interim_dir"] / f"{number:02}_{slug}.parquet")

    # ---- Validation -----------------------------------------------------
    number = len(STEPS) + 1
    tag = f"STEP {number:02}: VALIDATION"
    log.info(f"{tag} STARTED")
    t0 = time.perf_counter()
    rows_before = len(df)
    check = validate(df, cfg)
    for i, r in enumerate(check.rules, start=1):
        status = "PASS" if r.passed else f"FAIL ({r.failed:,} rows)"
        kv(log, f"Rule {i:02}", f"{r.rule} | {status}")
        if not r.passed:
            log.warning(f"Rule failed: {r.rule} | {r.failed:,} rows")
    report.validation = [{"rule": r.rule, "level": r.level, "failed": r.failed,
                          "passed": r.passed} for r in check.rules]
    if len(check.invalid):
        quarantine_parts.append(check.invalid.assign(quarantine_step="VALIDATION"))
    df = check.valid
    secs = time.perf_counter() - t0
    log.info(f"{tag} COMPLETED | Rows: {rows_before:,} -> {len(df):,} | "
             f"Duration: {secs:.2f} sec")
    blank_line(log)
    report.add_step(StepRecord("VALIDATION", rows_before, len(df), round(secs, 3),
                               {"rules": len(check.rules),
                                "failed_rules": sum(not r.passed for r in check.rules)}))

    if not check.dataset_ok:
        report.finish(df, "FAILED", time.perf_counter() - start)
        report.save(paths["report_file"])
        log.error("CLEANING PIPELINE FAILED | Dataset rule broken, nothing saved")
        blank_line(log)
        raise ValidationError("Dataset-level validation failed")

    # ---- Reviews table (second output) ---------------------------------
    number += 1
    tag = f"STEP {number:02}: REVIEWS TABLE"
    log.info(f"{tag} STARTED")
    t0 = time.perf_counter()
    review_result = reviews.run(df, cfg)
    reviews_df = review_result.df
    for key, value in review_result.details.items():
        kv(log, key, value)
    secs = time.perf_counter() - t0
    log.info(f"{tag} COMPLETED | Products: {len(df):,} -> Reviews: {len(reviews_df):,} | "
             f"Duration: {secs:.2f} sec")
    blank_line(log)
    report.add_step(StepRecord("REVIEWS TABLE", len(df), len(reviews_df), round(secs, 3),
                               review_result.details))
    report.reviews_rows = len(reviews_df)

    # ---- Save -----------------------------------------------------------
    quarantine = pd.concat(quarantine_parts, ignore_index=True) if quarantine_parts \
        else pd.DataFrame()
    report.quarantined_rows = len(quarantine)

    log.info("SAVE OUTPUTS STARTED")
    if dry_run:
        kv(log, "Saved", "nothing (dry run)")
    else:
        data_io.save_parquet(df, paths["processed_file"])
        kv(log, "Clean data", f"{_rel(paths['processed_file'])} "
                              f"({data_io.file_size_mb(paths['processed_file']):.2f} MB)")
        data_io.save_parquet(reviews_df, paths["reviews_file"])
        kv(log, "Reviews table", f"{_rel(paths['reviews_file'])} "
                                 f"({data_io.file_size_mb(paths['reviews_file']):.2f} MB)")
        if len(quarantine):
            data_io.save_csv(quarantine, paths["quarantine_file"])
            kv(log, "Quarantine", f"{_rel(paths['quarantine_file'])} "
                                  f"({len(quarantine):,} rows)")
        else:
            kv(log, "Quarantine", "0 rows")
        kv(log, "Report", _rel(paths["report_file"]))

    total = time.perf_counter() - start
    report.finish(df, "SUCCESS", total)
    if not dry_run:
        report.save(paths["report_file"])
    log.info("SAVE OUTPUTS COMPLETED")
    blank_line(log)

    kv(log, "Rows raw -> clean", f"{report.steps[0].rows_before:,} -> {len(df):,}")
    kv(log, "Columns", f"{df.shape[1]}")
    kv(log, "Rows quarantined", f"{len(quarantine):,}")
    kv(log, "Reviews table rows", f"{len(reviews_df):,}")
    log.info(f"CLEANING PIPELINE COMPLETED | Duration: {total:.2f} sec")
    blank_line(log)
    return df
