"""Plot the training losses of the main heads of the search of #486 against
the attention head, on the same batches.

Reads results/search_losses.csv (collect_search.py): the mean loss on f^(0) of
each 100 steps, for the head seed 20260722 of each variation. One column for
each group of heads. The first row has the loss, and the second row the loss
minus the loss of the attention head. Each point is the mean of 500 steps. All
heads read one stream, so the difference of two heads at one step is on the
same batches. After the warm-up (step 2,000), the highest point above the
range of the second row gets a triangle, and the figure gives its step and its
height. Each variation keeps its color in all columns.

Usage:
    python3 plot_search_losses.py [--losses <csv>] [--out <png>] \\
        [--heads <title>=<variation>,<variation> --heads ...]
With no --heads, the figure has the groups of MAIN.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_jobs import SEARCH  # noqa: E402

LOSSES = HERE.parent / "results" / "search_losses.csv"
OUT = HERE.parent / "plots" / "search_loss_curves.png"
ATTENTION = "attention head"
ROWS = 5                               # the rows of 100 steps in one point
BLOCK = 100 * ROWS                     # the steps of one point
LOW = (-0.0040, 0.0030)                # the range of the second row
START = 2000                           # the end of the warm-up
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# The main groups: the blocks and the norm at the constant rate of the
# attention head, then the rate schedule, the dropout and the rolled latents.
MAIN = [("Constant rate 1e-3: blocks and norm",
         ["b1_w1280", "b4_w1280", "b4_w1280_layer", "b8_w1280_layer"]),
        ("Rate 5e-4, warm-up, cosine: dropout and rolled latents",
         ["b8_w1280_layer_lr5_warm1000_cosine",
          "b8_w1280_layer_drop10_lr5_warm1000_cosine",
          "b8_w1280_layer_k3_c25_lr5_warm1000_cosine",
          "b4_w1280_layer_k3_c25_lr5_warm1000_cosine"])]
NORMS = {"layer": "LayerNorm", "final": "final LayerNorm", "sphere": "sphere"}
SCHEDULES = {"cosine": "cosine rate", "wsd": "final decay of the rate"}


def label(variation):
    """b4_w1280_layer_k3_c25 -> 4 blocks, LayerNorm, 3 rolled latents (25%).
    The percent is the weight of the rolled latents in the loss: the value of
    _c, else the same weight for each copy (K / (K + 1) for the K copies)."""
    (blocks, hidden, norm, gate, drop, depth, share, rate, warm,
     schedule) = SEARCH.fullmatch(variation).groups()
    parts = [f"{blocks} block{'s' if blocks != '1' else ''}"]
    if hidden != "1280":
        parts.append(f"width {hidden}")
    if norm:
        parts.append(NORMS[norm])
    if gate:
        parts.append("SwiGLU")
    if drop:
        parts.append(f"dropout {int(drop) / 100:g}")
    if depth:
        k = int(depth)
        weight = int(share) if share else round(100 * k / (k + 1))
        parts.append(f"{k} rolled latent{'s' if k != 1 else ''} ({weight}%)")
    if rate:
        parts.append(f"rate {rate}e-4")
    if warm:
        parts.append("warm-up")
    if schedule:
        parts.append(SCHEDULES[schedule])
    return ", ".join(parts)


def read_losses(path):
    """``{column: [the mean loss of each 100 steps]}`` of search_losses.csv."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {name: [float(r[name]) for r in rows]
            for name in rows[0] if name != "step"}


def points(values):
    """``(steps, means)`` of the blocks of BLOCK steps."""
    means = [statistics.fmean(values[i:i + ROWS])
             for i in range(0, len(values) - ROWS + 1, ROWS)]
    return [(i + 0.5) * BLOCK for i in range(len(means))], means


def difference(values, control):
    return [a - b for a, b in zip(values, control)]


def mark_high(ax, name, color, steps, values):
    """A triangle at the top of the panel at the highest point after START,
    when it is above the range. The text of the point goes to the list of the
    panel."""
    late = [i for i, step in enumerate(steps) if step > START]
    top = max(late, key=values.__getitem__)
    if values[top] > LOW[1]:
        ax.plot([steps[top]], [LOW[1] * 0.97], marker="^", ms=8, color=color,
                mec="white", clip_on=False, zorder=6)
        ax.high = getattr(ax, "high", []) + [
            f"{name}: +{values[top]:.3f} at step {steps[top]:,.0f}"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:g}k")


def draw_column(axes, title, runs, control):
    """One group of heads: the loss, then the difference."""
    top, low = axes
    top.plot(*points(control), color=INK, lw=2.2, label=ATTENTION, zorder=5)
    low.axhline(0, color=INK, lw=2.2, zorder=5)
    for variation, color, values in runs:
        name = label(variation)
        top.plot(*points(values), color=color, lw=1.6, label=name)
        steps, gaps = points(difference(values, control))
        low.plot(steps, gaps, color=color, lw=1.6)
        mark_high(low, name, color, steps, gaps)
    top.set_title(title, loc="left", fontsize=11, color=INK)
    top.set_ylim(0.156, 0.178)
    low.set_ylim(*LOW)
    if getattr(low, "high", None):
        low.text(0.99, 0.03, "above the range (triangles)\n" + "\n".join(
            low.high), transform=low.transAxes, ha="right", va="bottom",
            fontsize=8, color=MUTED)
    low.set_xlabel("training step", color=MUTED)
    low.legend(*top.get_legend_handles_labels(), frameon=False, fontsize=8.5,
               ncol=1, loc="upper left", bbox_to_anchor=(0.0, -0.16))
    for ax in axes:
        style(ax)
        ax.set_xlim(0, 30000)


def groups(specs):
    """``[(title, [variation, ...])]`` of the --heads values."""
    return [(title, names.split(",")) for title, names in
            (spec.split("=", 1) for spec in specs)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--losses", default=str(LOSSES))
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--heads", action="append",
                   help="<title>=<variation>,<variation>")
    a = p.parse_args(argv)
    losses = read_losses(a.losses)
    columns = groups(a.heads) if a.heads else MAIN
    order = dict.fromkeys(v for _, names in columns for v in names)
    if len(order) > len(COLORS):
        raise SystemExit(f"{len(order)} variations: at most {len(COLORS)}")
    colors = dict(zip(order, COLORS))
    fig, axes = plt.subplots(2, len(columns), squeeze=False,
                             figsize=(7.6 * len(columns), 9.4))
    for column, (title, names) in zip(axes.T, columns):
        draw_column(column, title, [(v, colors[v], losses[v]) for v in names],
                    losses[ATTENTION])
    axes[0][0].set_ylabel("training loss, mean of 500 steps", color=MUTED)
    axes[1][0].set_ylabel("loss minus the loss of the attention head\n"
                          "(lower is better)", color=MUTED)
    fig.text(0.01, 0.005, "One head seed (20260722) for each variation. "
             "(25%): the weight of the rolled latents in the loss.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(a.out, dpi=140)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
