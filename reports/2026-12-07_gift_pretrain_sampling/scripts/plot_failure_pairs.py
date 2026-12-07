"""The worst training windows of 2 models, with the forecasts of both: the released Timestral-5M (blue) and the D2Z
save of step 320,000 (red).

    python plot_failure_pairs.py   # needs numpy and matplotlib. Reads failure_pairs.pkl of failure_pairs.py

For each model: the 12 sources with its highest median error ratio to seasonal naive (5 windows or more), and the
window of each source where this model has its highest ratio. The grid holds the union of these windows. A window
that both models picked has one panel. A panel shows the last 6 horizons of context, the truth, the median and the
10 % to 90 % band of each model, and the seasonal naive forecast (grey). The y axis shows the range of the forecast
region and of the last 2 horizons of context. Writes failure_pairs.png.
"""

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_failures import worst_sources

HERE = Path(__file__).parent
INK, SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
HUES = {"released": ("#0072B2", "released Timestral-5M"), "d2z_320000": ("#C8102E", "D2Z save of step 320,000")}


def panels(data: dict) -> list:
    """`(pickers, source, example)` of the union of the windows of both models."""
    out = []
    for i, name in enumerate(data["names"]):
        rows = [(source, ratios[i], None) for source, *ratios in data["rows"]]
        for source, _, _ in worst_sources(rows):
            example = data["worst"][name][source]
            same = next((p for p in out if p[1] == source and np.array_equal(p[2][3], example[3])), None)
            if same:
                same[0].append(name)
            else:
                out.append(([name], source, example))
    return out


def panel(ax, names: tuple, pickers: list, source: str, example: tuple) -> None:
    ratio_a, ratio_b, context, truth, qa, qb, naive = example
    h = len(truth)
    future = np.arange(h)
    ax.plot(np.arange(-len(context), 0), context, color=INK, linewidth=0.9)
    ax.plot(future, truth, color=INK, linewidth=1.5)
    ax.plot(future, naive, color=SECONDARY, linewidth=1, linestyle=":")
    for name, q in zip(names, (qa, qb)):
        hue = HUES[name][0]
        ax.fill_between(future, q[:, 0], q[:, 2], color=hue, alpha=0.15, linewidth=0)
        ax.plot(future, q[:, 1], color=hue, linewidth=1.7)
    ax.axvline(0, color=SECONDARY, linewidth=0.8)
    near = np.concatenate([context[-2 * h:], truth, qa.ravel(), qb.ravel(), naive])
    low, high = np.nanmin(near), np.nanmax(near)
    ax.set_ylim(low - 0.15 * (high - low + 1e-9), high + 0.15 * (high - low + 1e-9))
    ratios = dict(zip(names, (ratio_a, ratio_b)))
    picked = " and ".join("Timestral" if n == "released" else "D2Z" for n in pickers)
    ax.set_title(f"{source} (worst for {picked})\nerror / naive: D2Z {ratios['d2z_320000']:.1f}x, "
                 f"Timestral {ratios['released']:.1f}x", color=INK, fontsize=9.5, loc="left")
    ax.tick_params(labelsize=8)
    ax.grid(color=GRID, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    data = pickle.load(open(HERE.parent / "results" / "failure_pairs.pkl", "rb"))
    found = panels(data)
    cols = 4
    rows = -(-len(found) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(22, 3.9 * rows + 1.5), facecolor="white", squeeze=False)
    for ax, (pickers, source, example) in zip(axes.flat, found):
        panel(ax, data["names"], pickers, source, example)
    for ax in axes.flat[len(found):]:
        ax.axis("off")
    handles = [Line2D([], [], color=INK, linewidth=1.5), Line2D([], [], color=SECONDARY, linestyle=":")]
    labels = ["the series (context, then the truth)", "seasonal naive forecast"]
    for hue, label in HUES.values():
        handles += [Line2D([], [], color=hue, linewidth=1.7), Patch(color=hue, alpha=0.15)]
        labels += [f"median of the {label}", f"10 % to 90 % of the {label}"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.suptitle(f"The worst training windows of each model, with the forecasts of both ({len(data['rows']):,} windows "
                 f"of GiftEvalPretrain; x: steps from the forecast start)", color=INK, fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(HERE.parent / "plots" / "failure_pairs.png", dpi=90)
    plt.close(fig)
    print(f"{len(found)} panels")


if __name__ == "__main__":
    main()
