"""cf#513: the seeds of each reference at each head stop (the same recipe, another --seed): [E+Lrep] (seeds 1 and 2)
and the contrastive reference (the contrastive loss with the sphere, seeds 1, 2 and 3). GM-MASE and GM-CRPS at the
context 32,768, all horizons, with the seed gap (the highest score minus the lowest score) at each stop.
Through plot_scores_by_horizon.py, the script reads the files outside the repository that the docstring of that
script lists.
    python3 plot_seed_pairs.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from plot_scores_by_horizon import REF_C, REF_L, ours_points

OUT = Path(__file__).parent
REFERENCES = [("[E+Lrep] (L_align)", [REF_L, REF_L + "_ab00_seed2"]),
              ("the contrastive reference (the contrastive loss with the sphere)",
               [REF_C, REF_C + "_abC0_seed2", REF_C + "_abC0_seed3"])]
SEED_STYLES = [("seed 1", "#0072b2", "-", "o"), ("seed 2", "#e69f00", "--", "s"), ("seed 3", "#009e73", ":", "^")]


def annotate_spread(ax, seeds):
    """Write the seed gap above each stop that has 2 seeds or more."""
    for k in sorted({k for points in seeds for k in points}):
        values = [points[k] for points in seeds if k in points]
        if len(values) >= 2:
            ax.annotate(f"{max(values) - min(values):.3f}", (k, max(values)), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9, color="#191919")


def panel(ax, runs, metric):
    seeds = [dict(ours_points(run, "ts", "all", metric)) for run in runs]
    for points, (label, color, line, marker) in zip(seeds, SEED_STYLES):
        steps = sorted(points)
        ax.plot(steps, [points[k] for k in steps], color=color, lw=2, ls=line, marker=marker, ms=7, label=label)
    annotate_spread(ax, seeds)
    ax.margins(y=0.15)
    ax.set_xticks((10, 20, 40, 60, 80))
    ax.set_xlabel("head stop (thousands of steps)")
    ax.set_ylabel(f"GM-{metric.upper()} (lower is better)")
    ax.grid(color="#ececec")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for row, (name, runs) in zip(axes, REFERENCES):
        for ax, metric in zip(row, ("mase", "crps")):
            panel(ax, runs, metric)
            ax.set_title(f"{name} · GM-{metric.upper()}", fontsize=11)
    axes[1, 0].legend(frameon=False)
    fig.suptitle("the seeds of each reference, the same recipe (--seed 1, 2 and 3) · each stop\n"
                 "context 32,768, all horizons · number: the seed gap (highest minus lowest)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = OUT / "seed_pairs.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
