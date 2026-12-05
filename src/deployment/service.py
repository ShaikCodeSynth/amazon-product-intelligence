"""Prediction service: loads the live model of one mode and predicts new products.

model     from the registry (models/registry.json); refused if its SHA-256 changed
features  the exact feature code of the modeling stage (build_features), with the
          mode's inputs, so the app prepares data exactly as during training
threshold the version's own threshold (chosen from mistake costs at training)
log       every prediction goes to the prediction log (monitoring/predictions.db)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..modeling import registry
from ..modeling.config import for_mode, model_inputs
from ..modeling.config import load_config as load_modeling_config
from ..modeling.explain import feature_weights, readable, text_labels
from ..modeling.features.build_features import build_features
from ..modeling.features.text_features import clean_titles
from ..monitoring.prediction_log import log_predictions, new_request_id
from .schema import required_columns, validate_frame, validate_product

RESULT_COLUMNS = ["product_id", "prob_high_rating", "prediction", "confidence"]


class PredictionService:
    def __init__(
        self,
        models_dir: Path,
        modeling_config: Path,
        limits: dict,
        mode: str = "reviewed",
        log_file: Path | None = None,
        threshold: float | None = None,
    ):
        self.model, self.entry, self.reference = registry.load(models_dir, mode)
        self.metadata = self.entry["metadata"]
        self.version = self.entry["version"]
        self.mode = mode
        self.modeling_cfg = for_mode(load_modeling_config(modeling_config), mode)
        self.inputs = model_inputs(self.modeling_cfg)
        self.required = required_columns(self.inputs)
        self.limits = limits
        self.log_file = log_file
        self.threshold = float(
            threshold if threshold is not None else self.metadata.get("decision", {}).get("threshold", 0.5)
        )
        self._labels = text_labels(self.modeling_cfg)
        self._weights = self._word_weights()

    # ---- information for the screens ------------------------------------------
    def uses(self, column: str) -> bool:
        return column in self.inputs

    def category_options(self) -> dict[str, list[str]]:
        """Categories the model knows (learned during training)."""
        encoder = self.model.named_steps["features"].named_transformers_["cat"]
        names = self.modeling_cfg["features"]["categorical"]
        return {name: sorted(map(str, cats)) for name, cats in zip(names, encoder.categories_, strict=True)}

    def _word_weights(self) -> pd.Series:
        """Weights of the review-title words (logistic regression only; empty otherwise)."""
        if not self.uses("review_title"):
            return pd.Series(dtype="float64")
        try:
            table = feature_weights(self.model, self._labels)
        except ValueError:
            return pd.Series(dtype="float64")
        if table.columns[1] != "weight":
            return pd.Series(dtype="float64")
        words = table[table["feature"].str.startswith("word: ")]
        return pd.Series(words["weight"].to_numpy(), index=words["feature"].str.removeprefix("word: "))

    def explain_words(self, review_title: str, top: int = 5) -> dict[str, list[str]]:
        """Words in these titles that the model links to high / not-high ratings."""
        if self._weights.empty:
            return {"high": [], "not_high": []}
        text = " " + clean_titles(pd.Series([review_title])).iloc[0] + " "
        found = self._weights[[f" {w} " in text for w in self._weights.index]]
        return {
            "high": found[found > 0].sort_values(ascending=False).head(top).index.tolist(),
            "not_high": found[found < 0].sort_values().head(top).index.tolist(),
        }

    def contributions(self, valid: pd.DataFrame, top: int = 8) -> pd.DataFrame:
        """Why this prediction: each feature's push (value x weight) for the first row.
        Positive = towards high rating. Logistic regression only; empty otherwise."""
        clf = self.model.named_steps["model"]
        if not hasattr(clf, "coef_"):
            return pd.DataFrame(columns=["feature", "push"])
        prep = self.model.named_steps["features"]
        row = prep.transform(build_features(valid.head(1), self.modeling_cfg))
        row = row.toarray()[0] if hasattr(row, "toarray") else np.asarray(row)[0]
        push = row * clf.coef_[0]
        names = [readable(n, self._labels) for n in prep.get_feature_names_out()]
        table = pd.DataFrame({"feature": names, "push": push})
        table = table[table["push"] != 0]
        return (
            table.reindex(table["push"].abs().sort_values(ascending=False).index)
            .head(top)
            .reset_index(drop=True)
        )

    # ---- predictions ------------------------------------------------------------------
    def _predict_valid(self, valid: pd.DataFrame) -> pd.DataFrame:
        X = build_features(valid, self.modeling_cfg)
        prob = self.model.predict_proba(X)[:, 1]
        result = valid[["product_id"]].copy()
        result["prob_high_rating"] = prob.round(3)
        result["prediction"] = ["High rating" if p >= self.threshold else "Not high" for p in prob]
        result["confidence"] = [confidence(p, self.threshold) for p in prob]
        return result

    def _log(
        self, valid: pd.DataFrame, result: pd.DataFrame, source: str, request_id: str, started: float
    ) -> None:
        if self.log_file is None or result.empty:
            return
        log_predictions(
            self.log_file,
            valid[self.inputs].reset_index(drop=True),
            result.reset_index(drop=True),
            request_id=request_id,
            source=source,
            mode=self.mode,
            model_version=self.version,
            threshold=self.threshold,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def predict_one(self, values: dict, source: str = "form") -> dict:
        """Predict one product (raises schema.InputError on bad input)."""
        started, request_id = time.perf_counter(), new_request_id()
        valid = validate_product(values, self.limits, self.required)
        result = self._predict_valid(valid)
        self._log(valid, result, source, request_id, started)
        row = result.iloc[0].to_dict()
        row["words"] = self.explain_words(valid.at[0, "review_title"])
        row["contributions"] = self.contributions(valid)
        row["discount_percentage"] = float(valid.at[0, "discount_percentage"])
        row.update(request_id=request_id, model_version=self.version, threshold=self.threshold)
        return row

    def predict_frame(
        self, df: pd.DataFrame, max_rows: int, source: str = "batch"
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predict many products. Returns (predictions, problems)."""
        if len(df) > max_rows:
            raise ValueError(f"The file has {len(df):,} rows; the limit is {max_rows:,}")
        started, request_id = time.perf_counter(), new_request_id()
        valid, problems = validate_frame(df, self.limits, self.required)
        if valid.empty:
            return pd.DataFrame(columns=RESULT_COLUMNS), problems
        predictions = self._predict_valid(valid)
        self._log(valid, predictions, source, request_id, started)
        extra = [c for c in ("product_name",) if c in valid.columns]
        if extra:
            predictions.insert(1, extra[0], valid[extra[0]].to_numpy())
        predictions = predictions.assign(
            model_version=self.version, threshold=self.threshold, request_id=request_id
        )
        return predictions, problems


def confidence(prob: float, threshold: float = 0.5) -> str:
    """Plain-language strength of a prediction: distance from the threshold."""
    distance = abs(prob - threshold)
    if distance >= 0.3:
        return "Strong"
    if distance >= 0.15:
        return "Moderate"
    return "Weak (close call)"
