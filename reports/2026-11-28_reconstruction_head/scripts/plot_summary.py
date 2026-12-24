"""The figures of the trial that read the compiled CSV files.

Reads results/trial_scores.csv (one dot for each head seed),
results/trial_variations.csv (the mean and the standard deviation over the
3 head seeds, and the control head), results/metric_ratios.csv and
results/speed.json. Writes plots/trial_summary.png (the scores),
plots/metric_ratios.png (the forest plot of the 16 ratio rows) and
plots/compute_time.png (the stacked bars of the compute time).

Usage: python3 plot_summary.py [--out <report folder>]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ORDER = ["block", "block_wide", "block_k3", "block_wide_k3", "linear"]
PANELS = (("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS"))
BLUE, LIGHT, GRAY = "#257de0", "#9dc8f7", "#666666"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def panel(ax, metric, label, scores, variations):
    """One metric: a dot for each head seed, the mean with an error bar of
    one standard deviation, and the level of the control head."""
    control = next(r for r in variations if r["variation"] == "control")
    ax.axhline(float(control[metric]), color=GRAY, lw=1.2, zorder=1,
               label="control head")
    for i, variation in enumerate(ORDER):
        seeds = [float(r[metric]) for r in scores
                 if r["variation"] == variation]
        ax.plot([i - 0.18] * len(seeds), seeds, "o", ms=5, mfc=LIGHT,
                mec="white", mew=0.6, zorder=2,
                label="one head seed" if i == 0 else None)
        row = next(r for r in variations if r["variation"] == variation)
        ax.errorbar([i], [float(row[metric])], yerr=[float(row[f"{metric}_std"])],
                    fmt="o", ms=5, color=BLUE, mec="white", mew=0.8,
                    ecolor=BLUE, elinewidth=1.8, capsize=5, zorder=3,
                    label="mean of 3 seeds ± 1 std" if i == 0 else None)
    ax.set_title(label, fontsize=10, color="#191919", loc="left")
    ax.set_ylabel(f"{label} (lower is better)", color=GRAY)
    ax.set_xticks(range(len(ORDER)),
                  [v + "\n(selected)" if v == "block_wide" else v
                   for v in ORDER], fontsize=9)
    style(ax)
    ax.margins(y=0.12)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=GRAY)


def summary(out):
    scores = [r for r in read(out / "results" / "trial_scores.csv")
              if r["variation"] != "control"]
    variations = read(out / "results" / "trial_variations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (metric, label) in zip(axes, PANELS):
        panel(ax, metric, label, scores, variations)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig, out / "plots" / "trial_summary.png"


def forest(out):
    """The 16 rows of metric_ratios.csv: a dot at the ratio and a line over
    the 95% interval, one panel for each metric, a line at 1."""
    rows = read(out / "results" / "metric_ratios.csv")
    pairs = list(dict.fromkeys(r["ratio"] for r in rows))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4.2))
    for ax, (metric, label) in zip(axes, PANELS):
        ax.axvline(1.0, color=GRAY, lw=1.2, zorder=1)
        y, ticks = 0, {}
        for pair in pairs:
            ax.text(0.02, y + 0.45, pair, fontsize=9, color="#191919",
                    transform=ax.get_yaxis_transform(), ha="left",
                    va="bottom")
            for r in rows:
                if r["ratio"] != pair or r["metric"] != metric:
                    continue
                low, high, value = (float(r[k]) for k in ("low", "high", "value"))
                ax.plot([low, high], [y, y], "-", color=BLUE, lw=1.8,
                        solid_capstyle="butt", zorder=2)
                ax.plot([value], [y], "o", ms=6, color=BLUE, mec="white",
                        mew=0.8, zorder=3)
                ticks[y] = f'{r["term"]} ({r["configs"]})'
                y -= 1
            y -= 1.6
        ax.set_title(label, fontsize=10, color="#191919", loc="left")
        ax.set_xlabel(f"{label} ratio (below 1 favors the first head)",
                      color=GRAY)
        style(ax)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ticks), list(ticks.values()), fontsize=9)
    axes[0].set_ylim(min(ticks) - 1, 1.6)
    fig.tight_layout()
    return fig, out / "plots" / "metric_ratios.png"


def bars(out):
    """The compute time of one head: the backbone passes and the own steps
    of block_wide, and one undivided bar for the control head."""
    speed = json.loads((out / "results" / "speed.json").read_text())
    passes = speed["block_wide"]["pass_seconds"]
    head = speed["block_wide"]["head_seconds"]
    rate = speed["control_probe"]["compute_steps_per_second"]
    control = 30000 / rate
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.barh([1], [passes], color=BLUE, edgecolor="white", lw=2,
            label="backbone passes")
    ax.barh([1], [head], left=[passes], color=LIGHT, edgecolor="white", lw=2,
            label="steps of the head")
    ax.barh([0], [control], color=GRAY, edgecolor="white", lw=2)
    ax.text(passes / 2, 1, f"{passes:,.0f} s", ha="center", va="center",
            color="white", fontsize=9)
    ax.text(passes + head + 40, 1, f"{head:,.0f} s", ha="left", va="center",
            color="#191919", fontsize=9)
    ax.text(control / 2, 0, f"{control:,.0f} s "
            f"(30,000 steps at the 500-step probe rate, {rate:.2f} steps/s)",
            ha="center", va="center", color="white", fontsize=9)
    ax.set_yticks([1, 0], ["block_wide", "control head"], fontsize=10)
    ax.set_xlabel("compute time of the training of one head (s)", color=GRAY)
    style(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, out / "plots" / "compute_time.png"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    out = p.parse_args(argv).out
    for fig, path in (summary(out), forest(out), bars(out)):
        fig.savefig(path, dpi=150)
        print(path)


if __name__ == "__main__":
    main()
