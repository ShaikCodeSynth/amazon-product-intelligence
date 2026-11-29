"""Write reports/analysis/analysis_summary.md: findings, charts and key tables."""

from datetime import datetime
from pathlib import Path

import pandas as pd

from .analyses import AnalysisResult

MAX_TABLE_ROWS = 10


def markdown_table(df: pd.DataFrame, max_rows: int = MAX_TABLE_ROWS) -> str:
    """Simple Markdown table (no extra packages needed)."""
    df = df.head(max_rows)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:,.2f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v).replace("|", "/")

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_summary(results: list[AnalysisResult], figure_files: dict[str, list[Path]],
                  path: Path, source_rows: int) -> None:
    lines = [
        "# Amazon Sales Dataset - Analysis Summary",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} from {source_rows:,} clean products.",
        "",
        "## Key findings",
        "",
    ]
    for result in results:
        lines += [f"- **{result.title}:** {result.findings[0]}"] if result.findings else []
    lines.append("")

    for result in results:
        lines += [f"## {result.title}", ""]
        lines += [f"- {f}" for f in result.findings]
        lines.append("")
        for fig_path in figure_files.get(result.title, []):
            rel = fig_path.relative_to(path.parent).as_posix()
            lines += [f"![{fig_path.stem}]({rel})", ""]
        for name, table in list(result.tables.items())[:1]:   # first table per analysis
            lines += [f"**{name.replace('_', ' ').capitalize()}**", "", markdown_table(table), ""]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
