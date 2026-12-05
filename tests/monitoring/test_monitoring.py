import numpy as np
import pandas as pd
import pytest

from src.monitoring import drift
from src.monitoring.health import daily_volume, mode_health
from src.monitoring.prediction_log import clear_log, log_predictions, read_log

MON = {"min_rows": 50, "psi_watch": 0.10, "psi_act": 0.25}


def inputs(n=400, price_factor=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "discounted_price": (rng.lognormal(6, 1, n) * price_factor).round(),
            "main_category": rng.choice(["Electronics", "Home", "Computers"], n, p=[0.5, 0.3, 0.2]),
            "about_product": ["fast charging cable " * int(k) for k in rng.integers(1, 5, n)],
        }
    )


def reference(seed=0):
    x = inputs(seed=seed)
    return drift.build_reference(
        x,
        ["discounted_price"],
        ["main_category"],
        ["about_product"],
        np.random.default_rng(seed).uniform(0, 1, len(x)),
    )


# ---- drift ------------------------------------------------------------------------------
def test_psi_is_zero_for_identical_shares_and_large_for_a_shift():
    assert drift.psi([0.5, 0.5], [0.5, 0.5]) == 0
    assert drift.psi([0.9, 0.1], [0.1, 0.9]) > 1
    with pytest.raises(ValueError):
        drift.psi([0.5, 0.5], [1.0])


def test_same_population_is_stable_and_a_price_rise_is_caught():
    ref = reference()
    same = inputs(seed=1)
    table = drift.drift_table(ref, same, np.random.default_rng(1).uniform(0, 1, 400), 0.1, 0.25)
    assert (table["status"] == "OK").all()
    risen = inputs(seed=1, price_factor=3)
    table = drift.drift_table(ref, risen, np.random.default_rng(1).uniform(0, 1, 400), 0.1, 0.25)
    top = table.iloc[0]
    assert top["input"] == "discounted_price" and top["status"] == "ACT"


def test_unseen_and_missing_categories_have_their_own_bins():
    p = drift.categorical_profile(["a", "a", "b", None])
    assert p["categories"] == ["a", "b", "(missing)"]
    assert drift.shares_now(p, ["c", "c"]) == [0, 0, 0, 1.0]  # all '(other)'


@pytest.mark.parametrize(
    "value, status", [(0.05, "OK"), (0.1, "WATCH"), (0.3, "ACT"), (float("nan"), "INSUFFICIENT")]
)
def test_status(value, status):
    assert drift.status(value, 0.1, 0.25) == status


# ---- prediction log -------------------------------------------------------------------------
def log_rows(db, n, version="reviewed-v1", source="form", price_factor=1.0, seed=1):
    x = inputs(n, price_factor, seed)
    pred = pd.DataFrame(
        {
            "product_id": [f"P{i}" for i in range(n)],
            "prob_high_rating": np.random.default_rng(seed).uniform(0, 1, n),
            "prediction": "High rating",
        }
    )
    return log_predictions(
        db,
        x,
        pred,
        request_id="r1",
        source=source,
        mode="reviewed",
        model_version=version,
        threshold=0.5,
        latency_ms=3.0,
    )


def test_log_round_trip(tmp_path):
    db = tmp_path / "p.db"
    assert read_log(db).empty  # no file yet
    assert log_rows(db, 5) == 5
    log = read_log(db)
    assert len(log) == 5 and log["discounted_price"].notna().all()
    assert set(log["model_version"]) == {"reviewed-v1"}
    assert read_log(db, mode="new_listing").empty


def test_log_rejects_misaligned_rows(tmp_path):
    with pytest.raises(ValueError):
        log_predictions(
            tmp_path / "p.db",
            inputs(3),
            pd.DataFrame({"product_id": ["a"], "prob_high_rating": [0.5], "prediction": ["x"]}),
            request_id="r",
            source="form",
            mode="reviewed",
            model_version="v",
            threshold=0.5,
            latency_ms=1,
        )


def test_clear_only_replay_rows(tmp_path):
    db = tmp_path / "p.db"
    log_rows(db, 4, source="form")
    log_rows(db, 6, source="replay")
    assert clear_log(db, source="replay") == 6
    assert set(read_log(db)["source"]) == {"form"}


# ---- health ------------------------------------------------------------------------------
def test_health_needs_enough_rows(tmp_path):
    db = tmp_path / "p.db"
    log_rows(db, 10)
    assert mode_health(db, "reviewed", "reviewed-v1", reference(), MON)["status"] == "INSUFFICIENT"


def test_health_judges_only_the_live_version(tmp_path):
    db = tmp_path / "p.db"
    log_rows(db, 400, version="reviewed-v1", price_factor=3)  # old version, drifted
    log_rows(db, 400, version="reviewed-v2", seed=2)  # new version, normal
    h = mode_health(db, "reviewed", "reviewed-v2", reference(), MON)
    assert h["rows"] == 400 and h["drift"].set_index("input").loc["discounted_price", "status"] == "OK"
    h_old = mode_health(db, "reviewed", "reviewed-v1", reference(), MON)
    assert h_old["status"] == "ACT" and "discounted_price" in h_old["message"]


def test_daily_volume(tmp_path):
    db = tmp_path / "p.db"
    log_rows(db, 3)
    log_rows(db, 2, source="batch")
    v = daily_volume(db)
    assert v["predictions"].sum() == 5 and set(v["source"]) == {"form", "batch"}
