"""Plot the GIFT-Eval scores of the heads of the search of #486 against the
attention head.

Reads results/search_scores.csv (compile_search.py). One row for each
variation, in the order of the mean GM-MASE. A dot for each head seed. For 3
seeds, also the mean (a diamond) and one standard deviation (a bar). The
attention head is the vertical line. The head of step 4 has a bold label and
a gray band.

Usage:  python3 plot_search_scores.py [--scores <csv>] [--out <png>]
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_search_losses import ATTENTION, label  # noqa: E402

SCORES = HERE.parent / "results" / "search_scores.csv"
OUT = HERE.parent / "plots" / "search_scores.png"
STEP4 = "b8_w1280_layer_k3_c25_lr5_warm1000_cosine"   # the rule of the log
PANELS = (("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS"))
BLUE, SEED, BAND = "#257de0", "#84b9f3", "#f0f0f0"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read_scores(path):
    """``({variation: {metric: [the value of each seed]}}, attention row)``."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    seeds = {}
    for r in rows:
        if r["variation"] != ATTENTION:
            for metric, _ in PANELS:
                seeds.setdefault(r["variation"], {}).setdefault(
                    metric, []).append(float(r[metric]))
    (attention,) = (r for r in rows if r["variation"] == ATTENTION)
    return seeds, attention


def draw_panel(ax, metric, name, order, seeds, attention):
    """One metric: the seeds, the mean and the std, and the attention head."""
    for y, variation in enumerate(order):
        values = seeds[variation][metric]
        if variation == STEP4:
            ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0)
        ax.plot(values, [y] * len(values), "o", ms=5.5, color=SEED,
                mec="white", mew=0.6, zorder=3)
        if len(values) > 1:
            mean, std = statistics.fmean(values), statistics.stdev(values)
            ax.plot([mean - std, mean + std], [y, y], color=BLUE, lw=2,
                    zorder=2)
            ax.plot([mean], [y], "D", ms=7, color=BLUE, mec="white", mew=0.8,
                    zorder=4)
    level = float(attention[metric])
    ax.axvline(level, color=INK, lw=1.5, zorder=1)
    ax.text(level, len(order) - 0.35, f" attention head {level:.4f}",
            fontsize=8.5, color=INK, va="bottom")
    ax.set_title(f"{name} (lower is better)", loc="left", fontsize=11,
                 color=INK, pad=16)
    ax.set_xlabel(f"{name} over the 97 configs", color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0)


def legend_handles():
    return [Line2D([], [], ls="", marker="o", ms=5.5, color=SEED,
                   label="one head seed"),
            Line2D([], [], color=BLUE, lw=2, marker="D", ms=7, mec="white",
                   label="mean of 3 seeds, ± 1 std")]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", default=str(SCORES))
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args(argv)
    seeds, attention = read_scores(a.scores)
    order = sorted(seeds, key=lambda v: -statistics.fmean(seeds[v]["gm_mase"]))
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.34 * len(order) + 2.2),
                             sharey=True)
    for ax, (metric, name) in zip(axes, PANELS):
        draw_panel(ax, metric, name, order, seeds, attention)
    axes[0].set_yticks(range(len(order)), [label(v) for v in order],
                       color=INK, fontsize=9)
    axes[0].get_yticklabels()[order.index(STEP4)].set_fontweight("bold")
    axes[0].set_ylabel("variation, best mean GM-MASE at the top",
                       color=MUTED)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    axes[1].legend(handles=legend_handles(), frameon=False, fontsize=9,
                   loc="center right")
    fig.text(0.01, 0.005, "Bold: the head of step 4. When not given: width "
             "1280, no norm, rate 1e-3, no warm-up, constant rate. (25%): "
             "the weight of the rolled latents in the loss. The attention "
             "head has a constant rate 1e-3.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(a.out, dpi=140)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
