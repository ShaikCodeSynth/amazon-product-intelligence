"""Save, load and use the trained model.

Saved files in models/:
    high_rating_model.joblib   - the full pipeline (features + model)
    model_metadata.json        - name, date, threshold, features, scores, versions

Demo from the project folder (predicts 5 products from the clean data):
    python -m src.modeling.predict
"""

import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn

MODEL_FILE = "high_rating_model.joblib"
METADATA_FILE = "model_metadata.json"


def save_model(model, metadata: dict, models_dir: Path) -> tuple[Path, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / MODEL_FILE
    meta_path = models_dir / METADATA_FILE
    joblib.dump(model, model_path)
    metadata = {
        **metadata,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
    }
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return model_path, meta_path


def load_model(models_dir: Path):
    model_path = models_dir / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model in {models_dir} - run: python -m src.modeling.main")
    metadata = json.loads((models_dir / METADATA_FILE).read_text(encoding="utf-8"))
    return joblib.load(model_path), metadata


def predict(model, X: pd.DataFrame) -> pd.DataFrame:
    """Probability of a high rating and the yes/no prediction for each product."""
    prob = model.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "product_id": X["product_id"].to_numpy(),
        "prob_high_rating": prob.round(3),
        "predicted_high_rating": (prob >= 0.5).astype(int),
    })


if __name__ == "__main__":
    from .config import load_config
    from .data_loader import load_products
    from .features.build_features import build_feature_table

    cfg = load_config()
    model, meta = load_model(cfg["paths"]["models_dir"])
    products = load_products(cfg["paths"]["products_file"]).head(5)
    X, y = build_feature_table(products, cfg)
    result = predict(model, X)
    result["actual_rating"] = products["rating"].to_numpy()
    print(f"Model: {meta['model']} (trained {meta['saved_at']})")
    print(result.to_string(index=False))
