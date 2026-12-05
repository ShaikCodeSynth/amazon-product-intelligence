from src.analysis.analyses import inr, overview, short


def test_overview_numbers(data, cfg):
    result = overview.run(data, cfg)
    kpis = dict(
        zip(result.tables["overview_kpis"]["metric"], result.tables["overview_kpis"]["value"], strict=True)
    )
    assert kpis["Products"] == 6
    assert kpis["Main categories"] == 3
    assert kpis["Total ratings"] == 2375
    assert kpis["Reviews in data"] == 8
    assert result.findings


def test_helpers():
    assert inr(1099.4) == "₹1,099"
    assert short("a" * 50, 10) == "a" * 9 + "…"
    assert short("short", 10) == "short"
