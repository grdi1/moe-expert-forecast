"""Draw the README's charts from results.json.

    python docs/figures/make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, GRID, GRAY, BLUE = "#191919", "#666666", "#e4e4e4", "#b9b9b9", "#257de0"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                     "font.size": 11, "svg.fonttype": "path", "text.color": INK, "axes.edgecolor": GRID})


def bars(ax, rows, limit, unit="", digits=1):
    """rows: (label, values of the single starts, highlighted). The bar is their mean, the dots are the starts."""
    height = 0.46
    for i, (label, values, strong) in enumerate(rows):
        mean = sum(values) / len(values)
        radius = 0.011 * limit
        bar = FancyBboxPatch((0, i - height / 2), mean, height, boxstyle="square,pad=0", lw=0,
                             fc=BLUE if strong else GRAY, zorder=2)
        ax.add_patch(bar)
        ax.scatter(values, [i] * len(values), s=16, color="white", edgecolor=INK, linewidth=0.8, zorder=3)
        ax.text(max(values) + 1.6 * radius, i, f"{mean:.{digits}f}{unit}", va="center", ha="left",
                fontweight="bold" if strong else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, limit)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", colors=SOFT)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), facecolor="white")
    plt.close(fig)


def main():
    with open(os.path.join(HERE, "results.json")) as f:
        data = json.load(f)
    for name, chart in data.items():
        panels = chart["panels"]
        n = [len(p["rows"]) for p in panels]
        fig, axes = plt.subplots(len(panels), 1, figsize=(8.6, 0.95 + 0.46 * sum(n) + 0.62 * len(panels)), dpi=160,
                                 gridspec_kw=dict(height_ratios=n), squeeze=False)
        for ax, p in zip(axes[:, 0], panels):
            bars(ax, p["rows"], chart["limit"], chart.get("unit", ""), chart.get("digits", 1))
            ax.set_title(p["title"], loc="left", fontsize=11, fontweight="bold", pad=6)
        axes[-1, 0].set_xlabel(chart["axis"], color=SOFT)
        fig.suptitle(chart["title"], x=0.012, ha="left", fontsize=13.5, fontweight="bold")
        fig.tight_layout(h_pad=1.4)
        save(fig, name + ".png")


if __name__ == "__main__":
    main()
