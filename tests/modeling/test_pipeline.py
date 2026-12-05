"""The whole modeling pipeline on the small test products, in a temporary folder."""

import json

import pytest

from src.modeling import registry
from src.modeling.pipeline import run_pipeline


@pytest.fixture
def tmp_cfg(cfg, products, tmp_path):
    products_file = tmp_path / "products.parquet"
    products.to_parquet(products_file)
    cfg["paths"] = {
        "products_file": products_file,
        "features_dir": tmp_path / "features",
        "models_dir": tmp_path / "models",
        "reports_dir": tmp_path / "reports",
        "log_file": tmp_path / "modeling.log",
    }
    cfg["bootstrap"]["samples"] = 50
    return cfg


@pytest.mark.parametrize("mode", ["reviewed", "new_listing"])
def test_pipeline_registers_a_live_version(tmp_cfg, mode):
    out = run_pipeline(tmp_cfg, ["logistic_regression"], mode=mode)
    v = out["version"]
    assert v["version"] == f"{mode}-v1" and v["status"] == "live"
    meta = v["metadata"]
    assert meta["mode"] == mode and 0.2 <= meta["decision"]["threshold"] <= 0.8
    assert meta["test_ranges"]["f1"]["low"] <= meta["test_scores"]["f1"]
    folder = tmp_cfg["paths"]["reports_dir"] / mode
    assert (folder / "metrics" / "threshold_costs.csv").exists()
    assert (folder / "figures" / "05_threshold_costs.png").exists()
    reference = json.loads((tmp_cfg["paths"]["models_dir"] / v["reference_file"]).read_text())
    assert reference["holdout_ids"] and "(model score)" not in reference["features"]
    if mode == "new_listing":
        assert "review_title" not in meta["inputs"]


def test_worse_model_is_rejected_by_the_gate(tmp_cfg):
    run_pipeline(tmp_cfg, ["logistic_regression"], mode="reviewed")
    tmp_cfg["registry"]["max_cv_f1_loss"] = -1.0  # impossible to pass
    out = run_pipeline(tmp_cfg, ["logistic_regression"], mode="reviewed")
    reg = registry.load_registry(tmp_cfg["paths"]["models_dir"])
    assert out["version"]["status"] == "rejected"
    assert reg["live"]["reviewed"] == "reviewed-v1"
