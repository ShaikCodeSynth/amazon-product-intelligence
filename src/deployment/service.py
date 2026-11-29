"""Prediction service: loads the saved model once and predicts new products.

It reuses the exact feature code of the modeling stage
(src/modeling/features/build_features.py), so the app builds features
exactly as during training.
"""

from pathlib import Path

import pandas as pd

from ..modeling.config import load_config as load_modeling_config
from ..modeling.explain import feature_weights, text_labels
from ..modeling.features.build_features import build_features
from ..modeling.features.text_features import clean_titles
from ..modeling.predict import load_model
from .schema import validate_frame, validate_product


class PredictionService:
    def __init__(self, models_dir: Path, modeling_config: Path, limits: dict,
                 threshold: float = 0.5):
        self.model, self.metadata = load_model(models_dir)
        self.modeling_cfg = load_modeling_config(modeling_config)
        self.limits = limits
        self.threshold = threshold
        self._weights = self._word_weights()

    # ---- information for the screens ------------------------------------------
    def category_options(self) -> dict[str, list[str]]:
        """Categories the model knows (learned during training)."""
        encoder = self.model.named_steps["features"].named_transformers_["cat"]
        names = self.modeling_cfg["features"]["categorical"]
        return {name: sorted(map(str, cats)) for name, cats in zip(names, encoder.categories_)}

    def _word_weights(self) -> pd.Series:
        """Weights of the review-title words (logistic regression only; empty otherwise).
        Title words carry the label 'word'; review / description words have their own."""
        try:
            table = feature_weights(self.model, text_labels(self.modeling_cfg))
        except ValueError:
            return pd.Series(dtype="float64")
        if table.columns[1] != "weight":
            return pd.Series(dtype="float64")
        words = table[table["feature"].str.startswith("word: ")]
        return pd.Series(words["weight"].to_numpy(),
                         index=words["feature"].str.removeprefix("word: "))

    def explain_words(self, review_title: str, top: int = 5) -> dict[str, list[str]]:
        """Words in these titles that the model links to high / not-high ratings."""
        if self._weights.empty:
            return {"high": [], "not_high": []}
        text = " " + clean_titles(pd.Series([review_title])).iloc[0] + " "
        found = self._weights[[f" {w} " in text for w in self._weights.index]]
        return {"high": found[found > 0].sort_values(ascending=False).head(top).index.tolist(),
                "not_high": found[found < 0].sort_values().head(top).index.tolist()}

    # ---- predictions ------------------------------------------------------------------
    def _predict_valid(self, valid: pd.DataFrame) -> pd.DataFrame:
        X = build_features(valid, self.modeling_cfg)
        prob = self.model.predict_proba(X)[:, 1]
        result = valid[["product_id"]].copy()
        result["prob_high_rating"] = prob.round(3)
        result["prediction"] = ["High rating" if p >= self.threshold else "Not high"
                                for p in prob]
        result["confidence"] = [confidence(p) for p in prob]
        return result

    def predict_one(self, values: dict) -> dict:
        """Predict one product (raises schema.InputError on bad input)."""
        valid = validate_product(values, self.limits)
        row = self._predict_valid(valid).iloc[0].to_dict()
        row["words"] = self.explain_words(valid.at[0, "review_title"])
        row["discount_percentage"] = float(valid.at[0, "discount_percentage"])
        return row

    def predict_frame(self, df: pd.DataFrame, max_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predict many products. Returns (predictions, problems)."""
        if len(df) > max_rows:
            raise ValueError(f"The file has {len(df):,} rows; the limit is {max_rows:,}")
        valid, problems = validate_frame(df, self.limits)
        if valid.empty:
            return pd.DataFrame(columns=["product_id", "prob_high_rating", "prediction",
                                         "confidence"]), problems
        predictions = self._predict_valid(valid)
        extra = [c for c in ("product_name",) if c in valid.columns]
        if extra:
            predictions.insert(1, extra[0], valid[extra[0]].to_numpy())
        return predictions, problems


def confidence(prob: float) -> str:
    """Plain-language strength of a prediction."""
    distance = abs(prob - 0.5)
    if distance >= 0.3:
        return "Strong"
    if distance >= 0.15:
        return "Moderate"
    return "Weak (close call)"
