import numpy as np
import pytest

from src.modeling.config import for_mode, load_config, model_inputs
from src.modeling.threshold import choose_threshold, cost_table
from src.modeling.uncertainty import bootstrap_scores

Y = [0, 0, 0, 0, 1, 1, 1, 1]
P = [0.1, 0.2, 0.35, 0.45, 0.3, 0.55, 0.8, 0.9]
GRID = [0.05, 0.95, 0.05]


def test_cost_table_counts_mistakes():
    row = cost_table(Y, P, 1, 1, GRID).set_index("threshold").loc[0.5]
    assert (row["false_positives"], row["false_negatives"], row["cost"]) == (0, 1, 1)


def test_equal_costs_pick_the_fewest_mistakes():
    t, table = choose_threshold(Y, P, 1, 1, GRID)
    assert t == 0.5 and table["cost"].min() == 1  # ties -> closest to 0.5


def test_expensive_misses_lower_the_threshold():
    cheap, _ = choose_threshold(Y, P, 1, 1, GRID)
    careful, _ = choose_threshold(Y, P, 1, 10, GRID)  # a missed 'high' costs 10x
    assert careful == 0.3 < cheap  # catch the 0.3 product


def test_bootstrap_range_contains_the_value():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.4 + rng.uniform(0, 0.6, 300), 0, 1)
    r = bootstrap_scores(y, p, 0.5, samples=200)
    for k in ("f1", "roc_auc", "accuracy"):
        assert r[k]["low"] <= r[k]["value"] <= r[k]["high"]
        assert r[k]["high"] - r[k]["low"] < 0.3
    assert bootstrap_scores(y, p, 0.5, samples=200) == r  # reproducible


def test_modes_drop_review_inputs():
    cfg = load_config()
    reviewed, new = for_mode(cfg, "reviewed"), for_mode(cfg, "new_listing")
    assert "review_title" in model_inputs(reviewed)
    assert not {"review_title", "review_content", "rating_count", "reviews_in_data"} & set(model_inputs(new))
    assert "about_product" in model_inputs(new)
    assert new["paths"]["metrics_dir"].parts[-2:] == ("new_listing", "metrics")
    assert cfg["features"]["numeric"] == load_config()["features"]["numeric"]  # not mutated


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="Unknown mode"):
        for_mode(load_config(), "tomorrow")
