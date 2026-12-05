import pytest
from sklearn.dummy import DummyClassifier

from src.modeling import registry

RULES = {"min_f1_gain_over_baseline": 0.05, "max_cv_f1_loss": 0.01}


def meta(f1=0.8, cv=0.7, baseline=0.0):
    return {"test_scores": {"f1": f1}, "baseline_test_f1": baseline, "cv_f1_mean": cv}


def model():
    return DummyClassifier().fit([[0], [1]], [0, 1])


def test_first_version_goes_live(tmp_path):
    v = registry.register(tmp_path, model(), meta(), "reviewed", RULES, {"rows": 2})
    reg = registry.load_registry(tmp_path)
    assert v["version"] == "reviewed-v1" and v["status"] == "live"
    assert reg["live"] == {"reviewed": "reviewed-v1"}
    assert (tmp_path / "reviewed-v1_reference.json").exists()
    assert [e["action"] for e in reg["events"]] == ["registered", "promoted"]


def test_versions_are_numbered_per_mode(tmp_path):
    registry.register(tmp_path, model(), meta(), "reviewed", RULES)
    registry.register(tmp_path, model(), meta(), "new_listing", RULES)
    v = registry.register(tmp_path, model(), meta(cv=0.75), "reviewed", RULES)
    assert v["version"] == "reviewed-v2"
    reg = registry.load_registry(tmp_path)
    assert reg["live"] == {"reviewed": "reviewed-v2", "new_listing": "new_listing-v1"}
    assert registry.entry(reg, "reviewed-v1")["status"] == "retired"


@pytest.mark.parametrize(
    "candidate, live_cv, passes",
    [
        (meta(f1=0.03), None, False),  # does not beat the baseline enough
        (meta(f1=0.8), None, True),  # first version
        (meta(cv=0.695), 0.70, True),  # within the allowed CV loss
        (meta(cv=0.68), 0.70, False),  # loses too much CV F1
    ],
)
def test_release_gate(candidate, live_cv, passes):
    live = None if live_cv is None else {"version": "x-v1", "metadata": {"cv_f1_mean": live_cv}}
    assert registry.gate(candidate, live, RULES)[0] is passes


def test_rejected_version_keeps_the_live_one(tmp_path):
    registry.register(tmp_path, model(), meta(cv=0.70), "reviewed", RULES)
    v = registry.register(tmp_path, model(), meta(cv=0.60), "reviewed", RULES)
    reg = registry.load_registry(tmp_path)
    assert v["status"] == "rejected" and reg["live"]["reviewed"] == "reviewed-v1"
    with pytest.raises(ValueError, match="release gate"):
        registry.promote(tmp_path, "reviewed-v2")


def test_load_checks_the_fingerprint(tmp_path):
    registry.register(tmp_path, model(), meta(), "reviewed", RULES, {"rows": 2})
    loaded, e, reference = registry.load(tmp_path, "reviewed")
    assert e["version"] == "reviewed-v1" and reference == {"rows": 2}
    with (tmp_path / "reviewed-v1.joblib").open("ab") as f:
        f.write(b"x")
    assert not registry.verify(tmp_path, e)
    with pytest.raises(registry.IntegrityError):
        registry.load(tmp_path, "reviewed")


def test_load_without_models_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        registry.load(tmp_path, "reviewed")


def test_rollback_goes_to_the_previous_version_only(tmp_path):
    for cv in (0.70, 0.71, 0.72):
        registry.register(tmp_path, model(), meta(cv=cv), "reviewed", RULES)
    back = registry.rollback(tmp_path, "reviewed", "complaints")
    reg = registry.load_registry(tmp_path)
    assert back["version"] == "reviewed-v2" and reg["live"]["reviewed"] == "reviewed-v2"
    assert registry.entry(reg, "reviewed-v3")["status"] == "retired"
    assert reg["events"][-1]["action"] == "rolled back"
    assert "complaints" in reg["events"][-1]["reason"]
    registry.rollback(tmp_path, "reviewed")  # v2 -> v1
    with pytest.raises(ValueError, match="No earlier version"):
        registry.rollback(tmp_path, "reviewed")  # never 'forward' to v3
