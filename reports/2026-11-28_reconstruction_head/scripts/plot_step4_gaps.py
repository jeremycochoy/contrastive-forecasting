"""The gap between the two heads at each stop of the two reference trainings.

Input: results/step4_head_gaps.csv (step4_agreement.py). Output, in plots/ of
the report folder: step4_head_gaps.png, one panel for each metric (left
GM-MASE, right GM-CRPS). The gap is the score of the selected head minus the
score of the attention head at the same checkpoint. The band is +/- the
training noise of the metric (the noise column of the input). The axis style
and the ticks are those of plot_step4.py.

Usage: python3 plot_step4_gaps.py [--gaps <csv>] [--out <report folder>]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plot_step4 import INK, METRICS, SEED1, SEED2, log_steps, style  # noqa: E402

HUE = "#257de0"   # the blue of the selected head in plot_step4.py
BAND = "#8c8c8c"  # the gray of the reference band of #482


def read(path):
    """{metric: {series: {stop: gap}}} and {metric: noise} of the gaps table."""
    gaps, noise = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            gaps.setdefault(r["metric"], {}).setdefault(r["series"], {})[
                int(r["stop_k"])] = float(r["gap"])
            noise[r["metric"]] = float(r["noise"])
    return gaps, noise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gaps", type=Path,
                   default=HERE.parent / "results" / "step4_head_gaps.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    gaps, noise = read(a.gaps)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (key, name) in zip(axes, METRICS):
        ax.axhspan(-noise[key], noise[key], color=BAND, alpha=0.25, lw=0,
                   zorder=0, label="± the training noise")
        ax.axhline(0.0, color=INK, ls=":", lw=1.0)
        for series, hollow in ((SEED1, False), (SEED2, True)):  # the markers of plot_step4.py
            points = sorted(gaps[key][series].items())
            ax.plot(*zip(*points), color=HUE, lw=2, marker="o", ms=6,
                    mfc="white" if hollow else HUE, label=series[len("Reference, "):])
        log_steps(ax)
        ax.set_xlabel("backbone steps (thousands, log scale)", color=INK)
        ax.set_ylabel(f"{name} gap (below 0: selected head better)", color=INK)
        ax.set_title(name, color=INK, fontsize=11)
        style(ax)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", frameon=False, fontsize=9, ncol=3)
    fig.suptitle("The gap at each checkpoint: the selected head minus the attention head",
                 color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = a.out / "plots" / "step4_head_gaps.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
