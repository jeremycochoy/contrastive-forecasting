"""The summary figure of the trial: GM-MASE and GM-CRPS of each variation.

Reads results/trial_scores.csv (one dot for each head seed) and
results/trial_variations.csv (the mean and the standard deviation over the
3 head seeds, and the control head). Writes plots/trial_summary.png.

Usage: python3 plot_summary.py [--out <report folder>]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ORDER = ["block", "block_wide", "block_k3", "block_wide_k3", "linear"]
PANELS = (("gm_mase", "GM-Relative MASE"), ("gm_crps", "GM-Relative CRPS"))


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def panel(ax, metric, label, scores, variations):
    """One metric: a dot for each head seed, the mean with an error bar of
    one standard deviation, and the level of the control head."""
    control = next(r for r in variations if r["variation"] == "control")
    ax.axhline(float(control[metric]), color="#666666", lw=1.2, zorder=1,
               label="control head")
    for i, variation in enumerate(ORDER):
        seeds = [float(r[metric]) for r in scores
                 if r["variation"] == variation]
        ax.plot([i - 0.18] * len(seeds), seeds, "o", ms=5, mfc="#9dc8f7",
                mec="white", mew=0.6, zorder=2,
                label="one head seed" if i == 0 else None)
        row = next(r for r in variations if r["variation"] == variation)
        ax.errorbar([i], [float(row[metric])], yerr=[float(row[f"{metric}_std"])],
                    fmt="o", ms=9, color="#257de0", mec="white", mew=1.5,
                    ecolor="#257de0", elinewidth=1.5, capsize=4, zorder=3,
                    label="mean of 3 seeds ± 1 std" if i == 0 else None)
    ax.set_title(label, fontsize=10, color="#191919", loc="left")
    ax.set_ylabel(f"{label} (lower is better)", color="#666666")
    ax.set_xticks(range(len(ORDER)),
                  [v + "\n(selected)" if v == "block_wide" else v
                   for v in ORDER], fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors="#666666")
    ax.margins(y=0.12)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    out = p.parse_args(argv).out
    scores = [r for r in read(out / "results" / "trial_scores.csv")
              if r["variation"] != "control"]
    variations = read(out / "results" / "trial_variations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (metric, label) in zip(axes, PANELS):
        panel(ax, metric, label, scores, variations)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = out / "plots" / "trial_summary.png"
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    main()
