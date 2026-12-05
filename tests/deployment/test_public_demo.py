"""Public demo mode: settings switch, demo traffic at start, read-only registry page."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.deployment.config import DEMO_ENV, LOG_ENV, load_config
from src.modeling.config import DEFAULT_CONFIG as MODELING_CONFIG
from src.monitoring import replay
from src.monitoring.prediction_log import read_log

from .conftest import make_products

PROJECT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("1", True), ("false", False)])
def test_env_switches_public_demo(monkeypatch, value, expected):
    monkeypatch.setenv(DEMO_ENV, value)
    assert load_config()["public_demo"] is expected


def test_public_demo_is_off_by_default(monkeypatch):
    monkeypatch.delenv(DEMO_ENV, raising=False)
    assert load_config()["public_demo"] is False


def demo_cfg(models_dir, tmp_path):
    products = tmp_path / "products.parquet"
    make_products().to_parquet(products)
    cfg = load_config()
    cfg["paths"] |= {
        "models_dir": models_dir,
        "modeling_config": MODELING_CONFIG,
        "products_file": products,
        "prediction_log": tmp_path / "log.db",
    }
    return cfg


def test_seed_fills_an_empty_log_once(models_dir, tmp_path):
    cfg = demo_cfg(models_dir, tmp_path)
    assert replay.seed_if_empty(cfg, rows=50, days=3) == 100  # 50 per mode
    log = read_log(cfg["paths"]["prediction_log"])
    assert set(log["source"]) == {"replay"} and set(log["mode"]) == {"reviewed", "new_listing"}
    assert replay.seed_if_empty(cfg, rows=50, days=3) == 0  # not empty any more


def test_seed_cleans_the_raw_data_when_missing(models_dir, tmp_path, monkeypatch):
    cfg = demo_cfg(models_dir, tmp_path)
    cfg["paths"]["products_file"].unlink()
    calls = []

    def fake_clean(argv):
        calls.append(argv)
        make_products().to_parquet(cfg["paths"]["products_file"])
        return 0

    monkeypatch.setattr("src.cleaning.main.main", fake_clean)
    assert replay.seed_if_empty(cfg, rows=10, days=2) == 20
    assert calls == [[]]


@pytest.mark.skipif(
    not (PROJECT / "models" / "registry.json").exists(),
    reason="train the models first: python -m src.modeling.main",
)
def test_registry_page_is_read_only_in_public_demo(monkeypatch, tmp_path):
    monkeypatch.setenv(DEMO_ENV, "true")
    monkeypatch.setenv(LOG_ENV, str(tmp_path / "demo.db"))
    st.cache_data.clear()  # get_config() is cached across app runs
    st.cache_resource.clear()
    try:
        at = AppTest.from_file(str(PROJECT / "app/pages/5_Model_Registry.py"), default_timeout=180).run()
        assert not at.exception
        assert not [b for b in at.button if b.label == "Roll back"]
        assert any("switched off on this public demo" in i.value for i in at.info)
        assert not read_log(tmp_path / "demo.db").empty  # demo traffic was added at start
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()


def test_community_cloud_is_detected_from_the_app_folder():
    import sys

    sys.path.insert(0, str(PROJECT / "app"))
    from common import on_community_cloud

    assert on_community_cloud(Path("/mount/src/amazon-product-intelligence"))
    assert not on_community_cloud(PROJECT)
