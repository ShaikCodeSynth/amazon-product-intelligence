"""Input drift: do the products sent to the model still look like the training products?

When a model is registered, a reference profile of its inputs is saved:
numbers -> the training deciles (10 bins) + a bin for missing values,
categories -> the 30 most common training values + '(other)',
text -> the number of words, treated as a number,
score -> the model's probabilities on the test products.

Later, the same bins are filled with the logged predictions and compared:

    PSI = sum over bins of (actual% - expected%) x ln(actual% / expected%)

Common reading: < 0.10 stable, 0.10 - 0.25 moderate shift, >= 0.25 major shift.
"""

import numpy as np
import pandas as pd

EPS = 1e-4
MISSING = "(missing)"
OTHER = "(other)"
SCORE = "(model score)"


# ---- profiles ------------------------------------------------------------------
def numeric_profile(values, bins: int = 10) -> dict:
    v = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    edges = (
        sorted(set(np.nanquantile(v, np.linspace(0, 1, bins + 1)[1:-1]).tolist())) if v.notna().any() else []
    )
    return {
        "kind": "numeric",
        "edges": edges,
        "shares": _numeric_shares(v, edges),
        "median": float(v.median()) if v.notna().any() else None,
    }


def _numeric_shares(values, edges: list[float]) -> list[float]:
    v = pd.to_numeric(pd.Series(values), errors="coerce").astype(float)
    idx = np.searchsorted(np.asarray(edges), v.to_numpy(), side="right")
    counts = np.bincount(idx[v.notna().to_numpy()], minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, float(v.isna().sum()))  # last bin = missing
    return (counts / max(len(v), 1)).tolist()


def categorical_profile(values, top: int = 30) -> dict:
    s = _as_category(values)
    keep = s.value_counts().index[:top].tolist()
    return {"kind": "categorical", "categories": keep, "shares": _cat_shares(s, keep)}


def _as_category(values) -> pd.Series:
    s = pd.Series(values).astype(object)
    return s.where(s.notna() & (s.astype(str) != ""), MISSING).astype(str)


def _cat_shares(values, categories: list[str]) -> list[float]:
    s = _as_category(values)
    s = s.where(s.isin(categories), OTHER)
    counts = s.value_counts()
    return [float(counts.get(c, 0)) / max(len(s), 1) for c in [*categories, OTHER]]


def word_count(values) -> pd.Series:
    return pd.Series(values).fillna("").astype(str).str.split().str.len()


def shares_now(profile: dict, values) -> list[float]:
    if profile["kind"] == "categorical":
        return _cat_shares(values, profile["categories"])
    if profile["kind"] == "text":
        return _numeric_shares(word_count(values), profile["edges"])
    return _numeric_shares(values, profile["edges"])


def build_reference(
    inputs: pd.DataFrame, numeric: list[str], categorical: list[str], text: list[str], scores, bins: int = 10
) -> dict:
    """Profile of every model input + the score, saved next to a model version."""
    features = {c: numeric_profile(inputs[c], bins) for c in numeric}
    features |= {c: categorical_profile(inputs[c]) for c in categorical}
    for c in text:
        p = numeric_profile(word_count(inputs[c]), bins)
        features[c] = {**p, "kind": "text"}
    return {"rows": int(len(inputs)), "features": features, "score": numeric_profile(scores, bins)}


# ---- comparison ----------------------------------------------------------------------
def psi(expected: list[float], actual: list[float]) -> float:
    """Empty bins are floored at 0.01% so the logarithm stays finite."""
    if len(expected) != len(actual):
        raise ValueError("expected and actual need the same bins")
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float, watch: float, act: float) -> str:
    if value is None or np.isnan(value):
        return "INSUFFICIENT"
    return "ACT" if value >= act else "WATCH" if value >= watch else "OK"


def drift_table(reference: dict, live: pd.DataFrame, scores, watch: float, act: float) -> pd.DataFrame:
    """One row per input (+ the score): PSI, medians, status. Highest PSI first."""
    rows = []
    for name, profile in reference["features"].items():
        values = live[name] if name in live.columns else pd.Series([None] * len(live))
        value = psi(profile["shares"], shares_now(profile, values))
        now = None
        if profile["kind"] == "numeric":
            now = pd.to_numeric(values, errors="coerce").median()
        elif profile["kind"] == "text":
            now = word_count(values).median()
        rows.append(
            {
                "input": name,
                "kind": profile["kind"],
                "psi": round(value, 4),
                "training_median": profile.get("median"),
                "live_median": None if now is None or pd.isna(now) else float(now),
                "status": status(value, watch, act),
            }
        )
    value = psi(reference["score"]["shares"], shares_now(reference["score"], scores))
    rows.append(
        {
            "input": SCORE,
            "kind": "score",
            "psi": round(value, 4),
            "training_median": reference["score"].get("median"),
            "live_median": float(pd.Series(scores).median()) if len(scores) else None,
            "status": status(value, watch, act),
        }
    )
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
