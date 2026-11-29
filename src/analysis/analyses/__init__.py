"""Analyses.

Every analysis has the same shape:

    def run(data: AnalysisData, cfg: dict) -> AnalysisResult

  - metrics  : key numbers, written to the log
  - tables   : result tables, saved as CSV in reports/analysis/tables/
  - figures  : charts, saved as PNG in reports/analysis/figures/
  - findings : plain-language sentences for analysis_summary.md
Analyses never save or log anything themselves; the pipeline does.
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from matplotlib.figure import Figure


@dataclass
class AnalysisResult:
    title: str
    metrics: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)


def inr(value: float) -> str:
    """₹1,099 style (no decimals)."""
    return f"₹{value:,.0f}"


def short(text: str, width: int = 45) -> str:
    """Cut long product names for charts and tables."""
    text = str(text)
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"
