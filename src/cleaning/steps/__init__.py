"""Cleaning steps.

Every step has the same shape:

    def run(df: pd.DataFrame, cfg: dict) -> StepResult

  - it never changes the input DataFrame (works on a copy)
  - it does not log; it returns `details` and the pipeline logs them
  - rows it rejects are returned in `quarantined` (with a reason)
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class StepResult:
    df: pd.DataFrame
    details: dict[str, Any] = field(default_factory=dict)
    quarantined: pd.DataFrame | None = None
