import pandas as pd

from src.analysis.analyses import correlations


def test_strength_labels():
    assert correlations.strength(0.9) == "strong"
    assert correlations.strength(-0.5) == "moderate"
    assert correlations.strength(0.25) == "weak"
    assert correlations.strength(0.05) == "no clear"


def test_strongest_pairs_sorted_by_absolute_value():
    m = pd.DataFrame([[1, 0.1, -0.8], [0.1, 1, 0.3], [-0.8, 0.3, 1]],
                     columns=list("abc"), index=list("abc"))
    pairs = correlations.strongest_pairs(m)
    assert (pairs["column_a"].iloc[0], pairs["column_b"].iloc[0]) == ("a", "c")
    assert len(pairs) == 3                                       # each pair once


def test_run_outputs(data, cfg):
    result = correlations.run(data, cfg)
    matrix = result.tables["correlation_matrix"].set_index("column")
    assert matrix.shape == (5, 5)
    assert (matrix.values.diagonal() == 1).all()
    assert "correlation_heatmap" in result.figures
