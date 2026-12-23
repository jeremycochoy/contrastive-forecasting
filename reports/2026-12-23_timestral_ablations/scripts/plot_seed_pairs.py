"""cf#513: the 2 seeds of each reference at each head stop (the same recipe, another --seed): the contrastive reference
(the contrastive loss with the sphere) and [E+Lrep], GM-MASE and GM-CRPS at the context 32,768, all horizons, with the gap seed 2 - seed 1 at each stop.
    python3 plot_seed_pairs.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from plot_ablation_bars import REF_C, REF_L
from plot_scores_by_horizon import ours_points

OUT = Path(__file__).parent
PAIRS = [("[E+Lrep] (L_align)", REF_L, REF_L + "_ab00_seed2"),
         ("the contrastive reference (the contrastive loss with the sphere)", REF_C, REF_C + "_abC0_seed2")]
SEED1, SEED2 = "#0072b2", "#e69f00"


def panel(ax, run1, run2, metric):
    p1, p2 = dict(ours_points(run1, "ts", "all", metric)), dict(ours_points(run2, "ts", "all", metric))
    ax.plot(sorted(p1), [p1[k] for k in sorted(p1)], color=SEED1, lw=2, marker="o", ms=7, label="seed 1")
    ax.plot(sorted(p2), [p2[k] for k in sorted(p2)], color=SEED2, lw=2, ls="--", marker="s", ms=7, label="seed 2")
    for k in sorted(set(p1) & set(p2)):
        ax.annotate(f"{p2[k] - p1[k]:+.3f}", (k, max(p1[k], p2[k])), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9, color="#191919")
    ax.set_xticks((10, 20, 40, 60, 80))
    ax.set_xlabel("head stop (thousands of steps)")
    ax.set_ylabel(f"GM-{metric.upper()} (lower is better)")
    ax.grid(color="#ececec")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for row, (name, run1, run2) in zip(axes, PAIRS):
        for ax, metric in zip(row, ("mase", "crps")):
            panel(ax, run1, run2, metric)
            ax.set_title(f"{name} · GM-{metric.upper()}", fontsize=11)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("cf#513 · the 2 seeds of each reference, the same recipe (--seed 1 and --seed 2) · each head stop · "
                 "context 32,768, all horizons · number: seed 2 minus seed 1", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "seed_pairs.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
