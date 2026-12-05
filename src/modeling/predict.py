"""Use a registered model from the command line.

Models are saved and loaded through the registry (src/modeling/registry.py):
    models/registry.json        - which version is live per mode, with SHA-256 and metadata
    models/<mode>-vN.joblib     - the full pipeline (features + model)

Demo from the project folder (predicts 5 products from the clean data):
    python -m src.modeling.predict                    # live 'reviewed' model
    python -m src.modeling.predict --mode new_listing
"""

import argparse

import pandas as pd


def predict(model, X: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Probability of a high rating and the yes/no prediction for each product."""
    prob = model.predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "product_id": X["product_id"].to_numpy(),
            "prob_high_rating": prob.round(3),
            "predicted_high_rating": (prob >= threshold).astype(int),
        }
    )


if __name__ == "__main__":
    from . import registry
    from .config import DEFAULT_MODE, for_mode, load_config
    from .data_loader import load_products
    from .features.build_features import build_feature_table

    parser = argparse.ArgumentParser(description="Predict 5 products with the live model.")
    parser.add_argument("--mode", default=DEFAULT_MODE)
    args = parser.parse_args()

    cfg = for_mode(load_config(), args.mode)
    model, entry, _ = registry.load(cfg["paths"]["models_dir"], args.mode)
    threshold = entry["metadata"]["decision"]["threshold"]
    products = load_products(cfg["paths"]["products_file"]).head(5)
    X, _ = build_feature_table(products, cfg)
    result = predict(model, X, threshold)
    result["actual_rating"] = products["rating"].to_numpy()
    print(f"Model: {entry['version']} ({entry['metadata']['model']}), threshold {threshold:.2f}")
    print(result.to_string(index=False))
