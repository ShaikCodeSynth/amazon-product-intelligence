"""The analysis pipeline: runs every analysis, logs it and saves all outputs."""

import time
from pathlib import Path
from typing import Callable

from . import charts
from .analyses import AnalysisResult, categories, correlations, overview, popularity, \
    pricing_discounts, ratings, reviews_users
from .config import PROJECT_DIR
from .data_loader import AnalysisData, load_data
from .logger import blank_line, get_logger, kv
from .report import write_summary

ANALYSES: dict[str, Callable[[AnalysisData, dict], AnalysisResult]] = {
    "overview": overview.run,
    "pricing_discounts": pricing_discounts.run,
    "ratings": ratings.run,
    "categories": categories.run,
    "popularity": popularity.run,
    "reviews_users": reviews_users.run,
    "correlations": correlations.run,
}


def _rel(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def run_pipeline(cfg: dict, only: list[str] | None = None) -> list[AnalysisResult]:
    paths = cfg["paths"]
    log = get_logger(paths["log_file"])
    charts.setup(cfg["charts"])
    start = time.perf_counter()

    names = only or cfg["analyses"]
    unknown = [n for n in names if n not in ANALYSES]
    if unknown:
        raise ValueError(f"Unknown analyses: {', '.join(unknown)}. "
                         f"Available: {', '.join(ANALYSES)}")

    # ---- Load -----------------------------------------------------------
    log.info("ANALYSIS PIPELINE STARTED")
    kv(log, "Config file", _rel(cfg["config_file"]))
    data = load_data(cfg)
    kv(log, "Products", f"{len(data.products):,} rows × {data.products.shape[1]} columns")
    kv(log, "Reviews", f"{len(data.reviews):,} rows")
    kv(log, "Outliers", "excluded" if cfg["settings"].get("exclude_outliers") else "included")
    kv(log, "Analyses", f"{len(names)} ({', '.join(names)})")
    blank_line(log)

    results: list[AnalysisResult] = []
    figure_files: dict[str, list[Path]] = {}
    n_tables = n_figures = 0

    # ---- Analyses ---------------------------------------------------------
    for number, name in enumerate(names, start=1):
        tag = f"STEP {number:02}: {name.replace('_', ' ').upper()}"
        log.info(f"{tag} STARTED")
        t0 = time.perf_counter()

        result = ANALYSES[name](data, cfg)
        for key, value in result.metrics.items():
            kv(log, key, value)

        for table_name, table in result.tables.items():
            table.to_csv(paths["tables_dir"] / f"{table_name}.csv", index=False,
                         encoding="utf-8-sig")
        saved = []
        for fig_name, fig in result.figures.items():
            fig_path = paths["figures_dir"] / f"{number:02}_{fig_name}.png"
            charts.save(fig, fig_path)
            saved.append(fig_path)
        figure_files[result.title] = saved
        n_tables += len(result.tables)
        n_figures += len(saved)

        kv(log, "Saved", f"{len(result.tables)} table(s), {len(saved)} chart(s)")
        log.info(f"{tag} COMPLETED | Duration: {time.perf_counter() - t0:.2f} sec")
        blank_line(log)
        results.append(result)

    # ---- Summary ----------------------------------------------------------
    write_summary(results, figure_files, paths["summary_file"], len(data.products))
    kv(log, "Tables", f"{n_tables} -> {_rel(paths['tables_dir'])}/")
    kv(log, "Charts", f"{n_figures} -> {_rel(paths['figures_dir'])}/")
    kv(log, "Summary", _rel(paths["summary_file"]))
    log.info(f"ANALYSIS PIPELINE COMPLETED | Duration: {time.perf_counter() - start:.2f} sec")
    blank_line(log)
    return results
