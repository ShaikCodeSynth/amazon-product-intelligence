"""Model registry: every trained model is a numbered version with a fingerprint.

models/
    registry.json                    which version is live per mode + the full history
    reviewed-v1.joblib               one file per version (never overwritten)
    reviewed-v1_reference.json       input profile used by the drift monitor

registry.json
    live      {mode: version}                  the version the app uses
    versions  [{version, mode, file, sha256, status, metadata, ...}]
    events    [{time, action, version, reason}]  audit trail: registered / promoted /
                                                 rejected / rolled back

A version is loaded only if the SHA-256 of its file still matches the
registry, so a swapped or damaged model file is refused instead of used.
Status: live (in use), retired (was live), rejected (failed the release gate).
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib

REGISTRY_FILE = "registry.json"


class IntegrityError(RuntimeError):
    """The model file does not match the fingerprint in the registry."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---- registry file ------------------------------------------------------------
def load_registry(models_dir: Path) -> dict:
    path = Path(models_dir) / REGISTRY_FILE
    if not path.exists():
        return {"live": {}, "versions": [], "events": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(models_dir: Path, registry: dict) -> Path:
    path = Path(models_dir) / REGISTRY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(registry, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)  # write-then-rename: never a half-written file
    return path


def entry(registry: dict, version: str) -> dict:
    for v in registry["versions"]:
        if v["version"] == version:
            return v
    raise KeyError(f"Version {version} is not in the registry")


def live_entry(registry: dict, mode: str) -> dict | None:
    version = registry["live"].get(mode)
    return entry(registry, version) if version else None


def next_version(registry: dict, mode: str) -> str:
    n = sum(v["mode"] == mode for v in registry["versions"]) + 1
    return f"{mode}-v{n}"


def _event(registry: dict, action: str, version: str, reason: str) -> None:
    registry["events"].append({"time": _now(), "action": action, "version": version, "reason": reason})


# ---- release gate ---------------------------------------------------------------
def gate(candidate: dict, live: dict | None, rules: dict) -> tuple[bool, str]:
    """Should a newly trained model replace the live one?
    candidate / live: metadata with test_scores.f1, baseline_test_f1 and cv_f1_mean."""
    gain = candidate["test_scores"]["f1"] - candidate["baseline_test_f1"]
    need = rules["min_f1_gain_over_baseline"]
    if gain < need:
        return False, f"test F1 beats the baseline by only {gain:.3f} (needs {need:.3f})"
    if live is not None:
        loss = live["metadata"]["cv_f1_mean"] - candidate["cv_f1_mean"]
        allowed = rules["max_cv_f1_loss"]
        if loss > allowed:
            return False, (
                f"CV F1 {candidate['cv_f1_mean']:.3f} is {loss:.3f} below live "
                f"{live['version']} ({live['metadata']['cv_f1_mean']:.3f}; "
                f"allowed {allowed:.3f})"
            )
        return True, (
            f"passes the gate: F1 gain over baseline {gain:.3f}, CV F1 "
            f"{candidate['cv_f1_mean']:.3f} vs live {live['metadata']['cv_f1_mean']:.3f}"
        )
    return True, f"first version of this mode; F1 gain over baseline {gain:.3f}"


# ---- write -------------------------------------------------------------------------
def register(
    models_dir: Path, model, metadata: dict, mode: str, rules: dict, reference: dict | None = None
) -> dict:
    """Save a new version, run the release gate and promote it if it passes."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    registry = load_registry(models_dir)
    version = next_version(registry, mode)
    model_file = f"{version}.joblib"
    joblib.dump(model, models_dir / model_file)
    ref_file = None
    if reference is not None:
        ref_file = f"{version}_reference.json"
        (models_dir / ref_file).write_text(json.dumps(reference, indent=2), encoding="utf-8")

    passed, reason = gate(metadata, live_entry(registry, mode), rules)
    new = {
        "version": version,
        "mode": mode,
        "file": model_file,
        "sha256": sha256(models_dir / model_file),
        "reference_file": ref_file,
        "status": "candidate",
        "registered": _now(),
        "gate": reason,
        "metadata": metadata,
    }
    registry["versions"].append(new)
    _event(registry, "registered", version, reason)
    if passed:
        _promote(registry, version, f"release gate passed: {reason}")
    else:
        new["status"] = "rejected"
        _event(registry, "rejected", version, reason)
    save_registry(models_dir, registry)
    return new


def _promote(registry: dict, version: str, reason: str) -> None:
    new = entry(registry, version)
    old = live_entry(registry, new["mode"])
    if old is not None and old["version"] != version:
        old["status"] = "retired"
    new["status"] = "live"
    registry["live"][new["mode"]] = version
    _event(registry, "promoted", version, reason)


def promote(models_dir: Path, version: str, reason: str = "manual promotion") -> dict:
    registry = load_registry(models_dir)
    if entry(registry, version)["status"] == "rejected":
        raise ValueError(f"{version} failed the release gate and cannot be promoted")
    _promote(registry, version, reason)
    save_registry(models_dir, registry)
    return entry(registry, version)


def rollback(models_dir: Path, mode: str, reason: str = "manual rollback") -> dict:
    """Make the newest retired version that is OLDER than the live one live again."""
    registry = load_registry(models_dir)
    current = live_entry(registry, mode)
    if current is None:
        raise ValueError(f"No live '{mode}' model")
    older = registry["versions"][: registry["versions"].index(current)]
    retired = [v for v in older if v["mode"] == mode and v["status"] == "retired"]
    if not retired:
        raise ValueError(f"No earlier version of '{mode}' to roll back to")
    target = retired[-1]
    _promote(registry, target["version"], f"rollback from {current['version']}: {reason}")
    registry["events"][-1]["action"] = "rolled back"
    save_registry(models_dir, registry)
    return target


# ---- read ------------------------------------------------------------------------------
def verify(models_dir: Path, version_entry: dict) -> bool:
    path = Path(models_dir) / version_entry["file"]
    return path.exists() and sha256(path) == version_entry["sha256"]


def load(models_dir: Path, mode: str, version: str | None = None):
    """(model, registry entry, reference profile) of the live version (or a given one)."""
    models_dir = Path(models_dir)
    registry = load_registry(models_dir)
    e = entry(registry, version) if version else live_entry(registry, mode)
    if e is None:
        raise FileNotFoundError(
            f"No live '{mode}' model in {models_dir} - train it first: python -m src.modeling.main"
        )
    path = models_dir / e["file"]
    if not path.exists():
        raise FileNotFoundError(f"Model file {e['file']} is missing")
    if sha256(path) != e["sha256"]:
        raise IntegrityError(
            f"{e['file']} does not match its SHA-256 in the registry - "
            "the file was changed or damaged; refusing to load it"
        )
    reference = None
    if e.get("reference_file") and (models_dir / e["reference_file"]).exists():
        reference = json.loads((models_dir / e["reference_file"]).read_text(encoding="utf-8"))
    return joblib.load(path), e, reference
