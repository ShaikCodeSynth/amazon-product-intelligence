"""Prediction log: every prediction the app makes, in one SQLite file.

monitoring/predictions.db, table 'predictions' - one row per product:
    logged_at      when (ISO time)
    request_id     one id per form submit / CSV upload / replay run
    source         form | batch | replay
    mode           reviewed | new_listing
    model_version  e.g. reviewed-v2 (which model answered)
    product_id, prob_high_rating, prediction, threshold
    latency_ms     time to validate + predict the whole request
    inputs         the model inputs as JSON (for the drift monitor)

SQLite needs no server, is safe for several app users at once and is part of
Python. The file is not stored in Git (it is created on the first prediction).
"""

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

TABLE = """CREATE TABLE IF NOT EXISTS predictions (
    logged_at TEXT NOT NULL, request_id TEXT NOT NULL, source TEXT NOT NULL,
    mode TEXT NOT NULL, model_version TEXT NOT NULL, product_id TEXT,
    prob_high_rating REAL NOT NULL, prediction TEXT NOT NULL, threshold REAL NOT NULL,
    latency_ms REAL, inputs TEXT NOT NULL)"""
COLUMNS = [
    "logged_at",
    "request_id",
    "source",
    "mode",
    "model_version",
    "product_id",
    "prob_high_rating",
    "prediction",
    "threshold",
    "latency_ms",
    "inputs",
]


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def _connect(db_file: Path) -> sqlite3.Connection:
    db_file = Path(db_file)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_file, timeout=10)
    con.execute(TABLE)
    return con


def log_predictions(
    db_file: Path,
    inputs: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    request_id: str,
    source: str,
    mode: str,
    model_version: str,
    threshold: float,
    latency_ms: float,
    logged_at: str | None = None,
) -> int:
    """Append one row per prediction. inputs and predictions are aligned row by row."""
    if len(inputs) != len(predictions):
        raise ValueError("inputs and predictions must have the same number of rows")
    when = logged_at or datetime.now().isoformat(timespec="seconds")
    records = inputs.astype(object).where(inputs.notna(), None).to_dict("records")
    rows = [
        (
            when,
            request_id,
            source,
            mode,
            model_version,
            str(pid),
            float(prob),
            pred,
            float(threshold),
            float(latency_ms),
            json.dumps(rec, default=str),
        )
        for rec, pid, prob, pred in zip(
            records,
            predictions["product_id"],
            predictions["prob_high_rating"],
            predictions["prediction"],
            strict=True,
        )
    ]
    with _connect(db_file) as con:
        con.executemany(f"INSERT INTO predictions VALUES ({','.join('?' * len(COLUMNS))})", rows)
    return len(rows)


def read_log(db_file: Path, mode: str | None = None, source: str | None = None) -> pd.DataFrame:
    """The log as a table; the logged inputs become columns again."""
    if not Path(db_file).exists():
        return pd.DataFrame(columns=COLUMNS)
    query, params = "SELECT * FROM predictions WHERE 1=1", []
    if mode:
        query, params = query + " AND mode = ?", [*params, mode]
    if source:
        query, params = query + " AND source = ?", [*params, source]
    with _connect(db_file) as con:
        log = pd.read_sql_query(query + " ORDER BY logged_at", con, params=params)
    if log.empty:
        return log
    inputs = pd.json_normalize(log["inputs"].map(json.loads).tolist())
    log["logged_at"] = pd.to_datetime(log["logged_at"])
    return pd.concat(
        [log.drop(columns="inputs"), inputs.drop(columns=[c for c in inputs.columns if c in log.columns])],
        axis=1,
    )


def clear_log(db_file: Path, source: str | None = None) -> int:
    """Delete logged rows (all, or one source such as 'replay'). Returns rows deleted."""
    if not Path(db_file).exists():
        return 0
    with _connect(db_file) as con:
        cur = con.execute(
            "DELETE FROM predictions" + (" WHERE source = ?" if source else ""), [source] if source else []
        )
        return cur.rowcount
