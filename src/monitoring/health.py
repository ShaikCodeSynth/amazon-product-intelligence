"""Health status of one mode, from its prediction log and its reference profile.

    INSUFFICIENT  fewer logged predictions than monitoring.min_rows - do not judge yet
    ACT           an input (or the score) shifted a lot (PSI >= psi_act): find out why,
                  retrain on recent products, run the release gate
    WATCH         moderate shift (PSI >= psi_watch): look again next week
    OK            within the limits

Only the predictions of the live version are compared with its reference,
so a new version starts with a clean slate.
"""

import pandas as pd

from .drift import SCORE, drift_table
from .prediction_log import read_log

PLAYBOOK = {
    "OK": "Nothing to do.",
    "WATCH": "Moderate change in the inputs. Check again next week; look for a cause "
    "(new categories, price changes).",
    "ACT": "Large change. Find the cause (data error or real market change), retrain on "
    "recent products and let the release gate decide.",
    "INSUFFICIENT": "Too few predictions to judge. Wait for more.",
}


def mode_health(db_file, mode: str, version: str, reference: dict | None, mon: dict) -> dict:
    """{status, rows, drift (table or None), message} for the live version of a mode."""
    log = read_log(db_file, mode=mode)
    log = log[log["model_version"] == version] if len(log) else log
    rows = len(log)
    if reference is None or rows < mon["min_rows"]:
        return {
            "status": "INSUFFICIENT",
            "rows": rows,
            "drift": None,
            "message": PLAYBOOK["INSUFFICIENT"]
            + (
                f" ({rows} of {mon['min_rows']} predictions logged.)"
                if reference
                else " (This version has no reference profile.)"
            ),
        }
    table = drift_table(reference, log, log["prob_high_rating"], mon["psi_watch"], mon["psi_act"])
    worst = (
        "ACT" if (table["status"] == "ACT").any() else "WATCH" if (table["status"] == "WATCH").any() else "OK"
    )
    top = table.iloc[0]
    return {
        "status": worst,
        "rows": rows,
        "drift": table,
        "message": f"{PLAYBOOK[worst]} Largest shift: {top['input']} (PSI {top['psi']:.2f}).",
    }


def daily_volume(db_file, mode: str | None = None) -> pd.DataFrame:
    log = read_log(db_file, mode=mode)
    if log.empty:
        return pd.DataFrame(columns=["day", "source", "predictions"])
    return (
        log.assign(day=log["logged_at"].dt.date)
        .groupby(["day", "source"])
        .size()
        .rename("predictions")
        .reset_index()
    )


__all__ = ["PLAYBOOK", "SCORE", "mode_health", "daily_volume"]
