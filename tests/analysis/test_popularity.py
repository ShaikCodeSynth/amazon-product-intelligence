import pandas as pd

from src.analysis.analyses import popularity


def test_top_share():
    counts = pd.Series([90, 5, 3, 1, 1, 0, 0, 0, 0, 0])
    assert popularity.top_share(counts, 0.10) == 90.0            # top 1 of 10 products


def test_run_outputs(data, cfg):
    result = popularity.run(data, cfg)
    top = result.tables["top_rated_products"]
    assert len(top) == 3
    assert top["rating_count"].iloc[0] == 1000
    assert result.metrics["Shared counts"].startswith("2 of top 3")   # P1 and P2 = 1000
