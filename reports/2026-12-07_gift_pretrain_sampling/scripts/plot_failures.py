"""Training windows where the best D2Z save forecasts worst, one window for each of the 12 worst sources.

    python plot_failures.py [<examples.pkl> <out.png> <model name>]   # needs numpy and matplotlib

Reads the output of failure_examples.py (default: failure_examples.pkl of the D2Z save of step 320,000).

A source counts with 5 or more scored windows. Its rank is the median, over its windows, of the MASE of the model
divided by the MASE of the seasonal naive forecast (above 1: worse than seasonal naive). Each panel shows the worst
window of the source: the last 6 horizons of context, the truth, the median forecast with its 10 % to 90 % band,
and the seasonal naive forecast. The y axis shows the range of the forecast region and of the last 2 horizons of
context: an older peak can leave the panel. Writes failures.png by default.
"""

import collections
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).parent
INK, SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
MODEL, NAIVE = "#0072B2", "#E69F00"
MIN_WINDOWS, PANELS = 5, 12


def worst_sources(rows: list) -> list:
    """`(source, median ratio, windows)` of the PANELS sources with the highest median ratio."""
    ratios = collections.defaultdict(list)
    for source, ratio, _ in rows:
        ratios[source].append(ratio)
    ranked = [(s, float(np.median(r)), len(r)) for s, r in ratios.items() if len(r) >= MIN_WINDOWS]
    return sorted(ranked, key=lambda item: -item[1])[:PANELS]


def panel(ax, source: str, median: float, count: int, example: tuple) -> None:
    ratio, model_mase, context, truth, quantiles, naive = example
    h = len(truth)
    past, future = np.arange(-len(context), 0), np.arange(h)
    ax.plot(past, context, color=INK, linewidth=1)
    ax.plot(future, truth, color=INK, linewidth=1.6)
    ax.fill_between(future, quantiles[:, 0], quantiles[:, 2], color=MODEL, alpha=0.25, linewidth=0)
    ax.plot(future, quantiles[:, 1], color=MODEL, linewidth=1.8)
    ax.plot(future, naive, color=NAIVE, linewidth=1.4, linestyle=":")
    ax.axvline(0, color=SECONDARY, linewidth=0.8)
    near = np.concatenate([context[-2 * h:], truth, quantiles.ravel(), naive])  # the y range of the forecast region
    low, high = np.nanmin(near), np.nanmax(near)
    ax.set_ylim(low - 0.15 * (high - low + 1e-9), high + 0.15 * (high - low + 1e-9))
    ax.set_title(f"{source}: this window {ratio:.1f}x the naive error\n"
                 f"(median {median:.2f}x over {count} windows)", color=INK, fontsize=10, loc="left")
    ax.tick_params(labelsize=8)
    ax.grid(color=GRID, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    source, out, model = (sys.argv[1:4] if len(sys.argv) > 1 else
                          (HERE / "failure_examples.pkl", HERE / "failures.png", "the D2Z save of step 320,000"))
    data = pickle.load(open(source, "rb"))
    fig, axes = plt.subplots(3, 4, figsize=(22, 13), facecolor="white")
    for ax, (source, median, count) in zip(axes.flat, worst_sources(data["rows"])):
        panel(ax, source, median, count, data["worst"][source])
    handles = [Line2D([], [], color=INK, linewidth=1.6), Line2D([], [], color=MODEL, linewidth=1.8),
               Patch(color=MODEL, alpha=0.25), Line2D([], [], color=NAIVE, linewidth=1.4, linestyle=":")]
    fig.legend(handles, ["the series (context, then the truth)", f"median forecast of {model}",
                         "10 % to 90 % of the forecast", "seasonal naive forecast"],
               loc="lower center", ncol=4, frameon=False, fontsize=12)
    fig.suptitle(f"Training windows of GiftEvalPretrain where the model fails most: the worst window of the "
                 f"{PANELS} sources with the highest median error ratio to seasonal naive "
                 f"({len(data['rows']):,} windows; x: steps from the forecast start)", color=INK, fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
