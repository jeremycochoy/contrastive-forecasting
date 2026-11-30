"""Plot the training losses of the heads of the search of #486 against the
attention head, on the same batches.

One column for each group of heads. The first row has the loss, and the second
row the loss minus the loss of the attention head. Each point is the mean of
500 steps. All heads read one stream, so the difference of two heads at one
step is on the same batch. A range of the second row cuts a spike, and the
figure says its step and its height.

Usage:
    python3 plot_search_losses.py --out <png> \\
        --heads <title>=<base folder>:<variation>,<variation> [--heads ...]
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONTROL = Path("/home/jupyter/cf_runs/hp64/ff/heads/eval")
RUN = ("g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_"
       "rollfix_wu10k")
BLOCK = 500                            # the steps of one point
LOW = (-0.0036, 0.0030)                # the range of the second row
SPIKE = 0.22                           # a loss above this is a spike
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# The readable text of each part of a name of the search (make_jobs.py).
NAMES = {"layer": "LayerNorm", "final": "final LayerNorm", "sphere": "sphere",
         "gate": "SwiGLU", "cosine": "cosine rate",
         "wsd": "final decay of the rate"}
PARTS = {"drop": "dropout {:.0%}", "k": "{} rolled latents", "c": "copies {}%",
         "lr": "rate {}e-4", "warm": "warm-up"}


def losses(path):
    """The loss of each step of a run, on f^(0)."""
    with open(path) as f:
        return [float(r.get("loss_f0") or r["loss"]) for r in csv.DictReader(f)]


def label(variation):
    """b4_w1280_layer -> 4 blocks, LayerNorm."""
    blocks, hidden, rest = re.fullmatch(r"b(\d+)_w(\d+)(.*)", variation).groups()
    parts = [f"{blocks} block{'s' if blocks != '1' else ''}"]
    if hidden != "1280":
        parts.append(f"width {hidden}")
    for part in filter(None, rest.split("_")):
        found = re.fullmatch(r"([a-z]+)(\d+)", part)
        if part in NAMES:
            parts.append(NAMES[part])
        elif found and found[1] == "drop":
            parts.append(f"dropout {int(found[2]) / 100:g}")
        else:
            parts.append(PARTS[found[1]].format(int(found[2])))
    return ", ".join(parts)


def head_losses(base, variation):
    """The losses of the first head seed of a variation in a base folder."""
    found = sorted(Path(base).glob(f"heads/*_h30k_{variation}_s*/qhead_*_losses.csv"))
    return losses(found[0])


def points(values):
    """``(steps, means)`` of the blocks of steps."""
    means = [statistics.fmean(values[i:i + BLOCK])
             for i in range(0, len(values) - BLOCK + 1, BLOCK)]
    return [(i + 0.5) * BLOCK for i in range(len(means))], means


def difference(values, control):
    n = min(len(values), len(control))
    return [a - b for a, b in zip(values[:n], control[:n])]


def spike(values):
    """``(step, loss)`` of the highest loss after the first steps."""
    start = 200
    top = max(range(start, len(values)), key=values.__getitem__)
    return top, values[top]


def mark_spike(ax, name, color, found):
    """A triangle at the top of the panel at the step of a loss spike. The
    text of the spike goes to the list of the panel."""
    step, height = found
    if height > SPIKE:
        ax.plot([step], [LOW[1] * 0.97], marker="^", ms=8, color=color,
                mec="white", clip_on=False, zorder=6)
        ax.spikes = getattr(ax, "spikes", []) + [
            f"{name}: {height:.2g} at step {step:,}"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:g}k")


def draw_column(axes, title, runs, control):
    """One group of heads: the loss, then the difference."""
    top, low = axes
    xs, means = points(control)
    top.plot(xs, means, color=INK, lw=2.2, label="attention head", zorder=5)
    low.axhline(0, color=INK, lw=2.2, zorder=5)
    for color, (variation, values) in zip(COLORS, runs):
        name = label(variation)
        top.plot(*points(values), color=color, lw=1.6, label=name)
        low.plot(*points(difference(values, control)), color=color, lw=1.6)
        mark_spike(low, name, color, spike(values))
    top.set_title(title, loc="left", fontsize=11, color=INK)
    top.set_ylim(0.160, 0.178)
    low.set_ylim(*LOW)
    if getattr(low, "spikes", None):
        low.text(0.99, 0.94, "loss spikes (triangles)\n" + "\n".join(
            low.spikes), transform=low.transAxes, ha="right", va="top",
            fontsize=8, color=MUTED)
    low.set_xlabel("training step", color=MUTED)
    low.legend(*top.get_legend_handles_labels(), frameon=False, fontsize=8.5,
               ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    for ax in axes:
        style(ax)
        ax.set_xlim(0, 30000)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--heads", action="append", required=True,
                   help="<title>=<base folder>:<variation>,<variation>")
    a = p.parse_args(argv)
    control = losses(next(CONTROL.glob(
        f"{RUN}_bb166k_h30k_control/qhead_*_losses.csv")))
    fig, axes = plt.subplots(2, len(a.heads), figsize=(7.6 * len(a.heads), 9.4),
                             squeeze=False)
    for column, spec in zip(axes.T, a.heads):
        title, rest = spec.split("=", 1)
        base, names = rest.rsplit(":", 1)
        draw_column(column, title, [(v, head_losses(base, v))
                                    for v in names.split(",")], control)
    axes[0][0].set_ylabel("training loss, mean of 500 steps", color=MUTED)
    axes[1][0].set_ylabel("loss minus the loss of the attention head\n"
                          "(lower is better)", color=MUTED)
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)


if __name__ == "__main__":
    main()
