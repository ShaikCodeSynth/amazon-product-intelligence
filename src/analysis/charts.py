"""One shared chart style, so every figure looks the same.

Rules (from the project's chart guidelines):
  - one colour for single-series charts; colour never carries meaning alone
  - thin bars with a small white gap, recessive grid, light axes
  - value labels only where they help (not on every point)
  - one y-axis per chart (never two scales)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

_STYLE: dict = {}
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}")  # 400000 -> 400,000


def setup(chart_cfg: dict) -> None:
    """Apply the chart style from the config (call once before plotting)."""
    c = chart_cfg["colors"]
    _STYLE.update(chart_cfg)
    plt.rcParams.update(
        {
            "font.family": [chart_cfg.get("font", "Segoe UI"), "DejaVu Sans"],
            "font.size": 10,
            "figure.facecolor": c["surface"],
            "axes.facecolor": c["surface"],
            "axes.edgecolor": c["axis"],
            "axes.labelcolor": c["muted"],
            "axes.titlecolor": c["ink"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 22,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": c["grid"],
            "grid.linewidth": 0.8,
            "xtick.color": c["muted"],
            "ytick.color": c["muted"],
            "legend.frameon": False,
            "savefig.dpi": chart_cfg.get("dpi", 150),
            "savefig.bbox": "tight",
        }
    )


def color(name: str) -> str:
    return _STYLE["colors"][name]


def new_figure(title: str, subtitle: str = "", height: float | None = None):
    """Figure with a left-aligned title and a muted subtitle under it."""
    fig, ax = plt.subplots(figsize=(_STYLE.get("width", 9), height or _STYLE.get("height", 5)))
    ax.set_title(title)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=color("muted"), fontsize=9.5, va="bottom")
    return fig, ax


def bar(
    ax, labels, values, horizontal: bool = False, value_fmt: str | None = None, highlight: int | None = None
) -> None:
    """Bars in the primary colour; optional value labels and one highlighted bar."""
    colors = [color("primary")] * len(values)
    if highlight is not None:
        colors[highlight] = color("secondary")
    kwargs = dict(color=colors, edgecolor=color("surface"), linewidth=1.5)

    # Positions (not labels) place the bars, so two items with the same
    # label still get their own bar.
    labels, values = list(labels), list(values)
    positions = range(len(values))
    if horizontal:
        bars = ax.barh(positions, values, height=0.65, **kwargs)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()  # largest on top
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(THOUSANDS)
    else:
        bars = ax.bar(positions, values, width=0.65, **kwargs)
        ax.set_xticks(positions, labels)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_axisbelow(True)

    if value_fmt:
        ax.bar_label(
            bars, labels=[value_fmt.format(v) for v in values], padding=3, color=color("ink"), fontsize=9
        )
        ax.margins(x=0.12) if horizontal else ax.margins(y=0.12)


def histogram(ax, values, bins, xlabel: str) -> None:
    ax.hist(values, bins=bins, color=color("primary"), edgecolor=color("surface"), linewidth=1.2)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Products")


def heatmap(ax, matrix, labels: list[str]) -> None:
    """Diverging heatmap (-1 blue ... 0 grey ... +1 red) with values in each cell."""
    cmap = LinearSegmentedColormap.from_list("diverging", _STYLE["colors"]["diverging"])
    im = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = matrix[i][j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="#ffffff" if abs(v) > 0.6 else color("ink"),
            )
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=color("muted"))


def sequential_cmap() -> LinearSegmentedColormap:
    """One hue, light -> dark (for counts, e.g. a confusion matrix)."""
    return LinearSegmentedColormap.from_list("sequential", ["#eef5fe", "#84b9f3", "#1757ac"])


def signed_bar(ax, labels, values, signed: bool = True) -> None:
    """Horizontal bars; with signed=True positive = blue pole, negative = red pole,
    with a zero line. Labels are plotted in the given order (bottom to top)."""
    labels, values = list(labels), list(values)
    blue, _, red = _STYLE["colors"]["diverging"]
    colors = [blue if (v >= 0 or not signed) else red for v in values]
    if not signed:
        colors = [color("primary")] * len(values)
    positions = range(len(values))
    ax.barh(positions, values, height=0.65, color=colors, edgecolor=color("surface"), linewidth=1.2)
    ax.set_yticks(positions, labels)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    if signed:
        ax.axvline(0, color=color("axis"), linewidth=1)


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
