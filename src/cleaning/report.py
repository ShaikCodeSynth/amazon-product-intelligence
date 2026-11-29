"""Cleaning report: a JSON summary of the whole run.

Saved to reports/data_cleaning/cleaning_report.json with:
input/output files, rows before/after every step, validation results,
quarantined rows and the final column types.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class StepRecord:
    step: str
    rows_before: int
    rows_after: int
    duration_sec: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class CleaningReport:
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    status: str = "RUNNING"
    input_file: str = ""
    output_file: str = ""
    reviews_file: str = ""
    quarantine_file: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    validation: list[dict[str, Any]] = field(default_factory=list)
    quarantined_rows: int = 0
    reviews_rows: int = 0
    final_shape: list[int] = field(default_factory=list)
    final_dtypes: dict[str, str] = field(default_factory=dict)
    duration_sec: float = 0.0

    def add_step(self, record: StepRecord) -> None:
        self.steps.append(record)

    def finish(self, df: pd.DataFrame, status: str, duration: float) -> None:
        self.status = status
        self.final_shape = list(df.shape)
        self.final_dtypes = {c: str(t) for c, t in df.dtypes.items()}
        self.duration_sec = round(duration, 3)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False,
                                   default=str), encoding="utf-8")
