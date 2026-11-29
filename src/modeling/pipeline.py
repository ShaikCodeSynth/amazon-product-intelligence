"""The modeling pipeline.

    01 BUILD FEATURES     feature table + target, saved to data/features/
    02 TRAIN TEST SPLIT   80/20, stratified, variants kept together
    03 CROSS VALIDATION   every model scored on 5 folds of the training data
    04 TEST EVALUATION    every model trained on all training data, scored on test
    05 EXPLAIN MODEL      which features drive the best model
    06 SAVE MODEL         best model + metadata to models/, report to reports/modeling/
"""

import time
from pathlib import Path

import pandas as pd

from ..analysis import charts
from . import evaluation, explain, predict, report
from .config import PROJECT_DIR
from .data_loader import load_products
from .estimators import ESTIMATORS, make_pipeline
from .features.build_features import (build_feature_table, numeric_columns, text_feature_name,
                                      text_specs)
from .features.target import class_balance
from .logger import blank_line, get_logger, kv
from .split import split_data, variant_groups

LABELS = report.LABELS


def _rel(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


class Step:
    """Logs 'STEP NN: NAME STARTED' ... 'COMPLETED | Duration' around a block."""

    def __init__(self, log, number: int, name: str):
        self.log, self.tag = log, f"STEP {number:02}: {name}"

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.log.info(f"{self.tag} STARTED")
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.log.info(f"{self.tag} COMPLETED | Duration: {time.perf_counter() - self.t0:.2f} sec")
            blank_line(self.log)


def run_pipeline(cfg: dict, model_names: list[str] | None = None) -> dict:
    paths = cfg["paths"]
    log = get_logger(paths["log_file"])
    charts.setup(cfg["charts"])
    start = time.perf_counter()
    names = model_names or list(cfg["models"])
    if "baseline" not in names:
        names = ["baseline", *names]                 # always compare against the baseline
    unknown = [n for n in names if n not in ESTIMATORS]
    if unknown:
        raise ValueError(f"Unknown models: {', '.join(unknown)}")

    log.info("MODELING PIPELINE STARTED")
    kv(log, "Config file", _rel(cfg["config_file"]))
    kv(log, "Goal", f"predict {cfg['target']['name']} "
                    f"({cfg['target']['source']} >= {cfg['target']['threshold']})")
    kv(log, "Models", ", ".join(names))
    blank_line(log)

    # ---- 01 features ------------------------------------------------------
    with Step(log, 1, "BUILD FEATURES"):
        products = load_products(paths["products_file"])
        X, y = build_feature_table(products, cfg)
        kv(log, "Products", f"{len(X):,}")
        kv(log, "Target balance", class_balance(y))
        kv(log, "Numeric features", ", ".join(numeric_columns(X, cfg)))
        kv(log, "Category features", ", ".join(cfg["features"]["categorical"]))
        for spec in text_specs(cfg):
            empty = int((X[text_feature_name(spec["column"])] == "").sum())
            kv(log, "Text feature", f"{spec['column']} -> TF-IDF (up to "
                                    f"{spec['max_features']:,} terms) | {empty} empty")
        paths["features_file"].parent.mkdir(parents=True, exist_ok=True)
        X.assign(**{y.name: y}).to_parquet(paths["features_file"], index=False)
        kv(log, "Saved", _rel(paths["features_file"]))

    # ---- 02 split ------------------------------------------------------------
    with Step(log, 2, "TRAIN TEST SPLIT"):
        groups = variant_groups(products["review_id"]) \
            if cfg["split"].get("group_variants", True) else None
        data = split_data(X, y, cfg["split"], groups)
        kv(log, "Train", f"{len(data.X_train):,} products | {class_balance(data.y_train)}")
        kv(log, "Test", f"{len(data.X_test):,} products | {class_balance(data.y_test)}")
        if groups is not None:
            multi = groups.value_counts()
            kv(log, "Variant groups", f"{groups.nunique():,} groups | "
                                      f"{int((multi > 1).sum()):,} with 2+ products kept together")
            overlap = set(groups.loc[data.X_train.index]) & set(groups.loc[data.X_test.index])
            kv(log, "Groups in both sets", f"{len(overlap)} (must be 0)")

    # ---- 03 cross-validation ---------------------------------------------------
    rows = []
    with Step(log, 3, "CROSS VALIDATION"):
        folds = cfg["cross_validation"]["folds"]
        kv(log, "Folds", f"{folds} (training data only)")
        for name in names:
            cv = evaluation.cross_validate_model(make_pipeline(name, data.X_train, cfg),
                                                 data.X_train, data.y_train, folds,
                                                 cfg["split"]["random_state"], data.groups_train)
            rows.append({"model": name, **cv})
            kv(log, LABELS[name], f"F1 {cv['cv_f1_mean']:.3f} ± {cv['cv_f1_std']:.3f} | "
                                  f"ROC-AUC {cv['cv_roc_auc_mean']:.3f} ± {cv['cv_roc_auc_std']:.3f}")

    # ---- 04 test evaluation --------------------------------------------------------
    trained = {}
    with Step(log, 4, "TEST EVALUATION"):
        for row in rows:
            model = make_pipeline(row["model"], data.X_train, cfg).fit(data.X_train, data.y_train)
            trained[row["model"]] = model
            test = evaluation.evaluate(model, data.X_test, data.y_test)
            row.update({f"test_{k}": v for k, v in test.items()})
            kv(log, LABELS[row["model"]],
               f"accuracy {test['accuracy']:.3f} | precision {test['precision']:.3f} | "
               f"recall {test['recall']:.3f} | F1 {test['f1']:.3f} | AUC {test['roc_auc']:.3f}")
        results = pd.DataFrame(rows)
        metric = cfg["selection_metric"]
        candidates = results[results["model"] != "baseline"]
        best = candidates.loc[candidates[f"cv_{metric}_mean"].idxmax(), "model"]
        base_f1 = results.set_index("model").loc["baseline", "test_f1"]
        best_f1 = results.set_index("model").loc[best, "test_f1"]
        kv(log, "Best model", f"{LABELS[best]} (highest cross-validated {metric.upper()})")
        kv(log, "Gain over baseline", f"F1 {base_f1:.3f} -> {best_f1:.3f}")
        if best_f1 <= base_f1:
            log.warning("Best model does not beat the baseline on the test set")

        paths["metrics_dir"].mkdir(parents=True, exist_ok=True)
        results.round(4).to_csv(paths["metrics_dir"] / "model_comparison.csv", index=False)
        figures = []
        for fig_name, fig in [
            ("01_roc_curves", evaluation.roc_figure(
                {LABELS[n]: m for n, m in trained.items()}, data.X_test, data.y_test)),
            ("02_confusion_matrix", evaluation.confusion_matrix_figure(
                trained[best], data.X_test, data.y_test, LABELS[best])),
        ]:
            charts.save(fig, paths["figures_dir"] / f"{fig_name}.png")
            figures.append(paths["figures_dir"] / f"{fig_name}.png")

    # ---- 05 explain ---------------------------------------------------------------------
    with Step(log, 5, "EXPLAIN MODEL"):
        explain_name = best if best != "baseline" else "logistic_regression"
        labels = explain.text_labels(cfg)
        weights = explain.feature_weights(trained[explain_name], labels)
        weights.round(5).to_csv(paths["metrics_dir"] / "feature_weights.csv", index=False)
        kind = weights.columns[1]
        if kind == "weight":
            pos = weights[weights[kind] > 0].head(5)["feature"].tolist()
            neg = weights[weights[kind] < 0].head(5)["feature"].tolist()
            kv(log, "Towards high", ", ".join(pos))
            kv(log, "Towards not high", ", ".join(neg))
        else:
            kv(log, "Most important", ", ".join(weights.head(8)["feature"]))
        fig = explain.weights_figure(weights, LABELS[explain_name], cfg["explain"]["top_n"])
        charts.save(fig, paths["figures_dir"] / "03_feature_weights.png")
        figures.append(paths["figures_dir"] / "03_feature_weights.png")

        # The logistic model is also explained when the forest wins (signed words are clearer)
        if explain_name != "logistic_regression" and "logistic_regression" in trained:
            lr_weights = explain.feature_weights(trained["logistic_regression"], labels)
            lr_weights.round(5).to_csv(paths["metrics_dir"] / "feature_weights_logistic.csv",
                                       index=False)
            fig = explain.weights_figure(lr_weights, LABELS["logistic_regression"],
                                         cfg["explain"]["top_n"])
            charts.save(fig, paths["figures_dir"] / "04_feature_weights_logistic.png")
            figures.append(paths["figures_dir"] / "04_feature_weights_logistic.png")
            weights = lr_weights
        kv(log, "Saved", f"{len(figures)} charts -> {_rel(paths['figures_dir'])}/")

    # ---- 06 save --------------------------------------------------------------------------
    with Step(log, 6, "SAVE MODEL"):
        best_row = results.set_index("model").loc[best]
        # Final model: trained on train + test, so it uses every product
        final = make_pipeline(best, X, cfg).fit(X, y)
        model_path, meta_path = predict.save_model(final, {
            "model": best,
            "goal": f"{cfg['target']['source']} >= {cfg['target']['threshold']}",
            "trained_on_rows": len(X),
            "features": {"numeric": numeric_columns(X, cfg),
                         "categorical": cfg["features"]["categorical"],
                         "text": [s["column"] for s in text_specs(cfg)]},
            "test_scores": {k.replace("test_", ""): round(float(v), 4)
                            for k, v in best_row.items() if k.startswith("test_")},
            "cv_f1_mean": round(float(best_row["cv_f1_mean"]), 4),
        }, paths["models_dir"])
        kv(log, "Model", f"{_rel(model_path)} (refit on all {len(X):,} products)")
        kv(log, "Metadata", _rel(meta_path))
        kv(log, "Metrics", f"{_rel(paths['metrics_dir'])}/model_comparison.csv")
        report.write_report(paths["report_file"], cfg, len(X), class_balance(y),
                            (len(data.X_train), len(data.X_test)), results, best, weights,
                            figures)
        kv(log, "Report", _rel(paths["report_file"]))

    log.info(f"MODELING PIPELINE COMPLETED | Duration: {time.perf_counter() - start:.2f} sec")
    blank_line(log)
    return {"results": results, "best": best, "model": final}
