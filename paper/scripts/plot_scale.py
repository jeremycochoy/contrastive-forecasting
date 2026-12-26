"""GM-MASE and GM-CRPS of our model at three sizes (3+3 layers at widths 64 and 128,
6+6 layers at width 256), with L_align and with L_contrastive, at each scored stop
up to 80k steps, at context 32,768: the scale appendix.

Reads paper/data/scale/scale_by_step.csv (built from the cf-513 orchestrator file
data/scale/cf513_scores_by_horizon.csv and data/timestral_backbone/scores_by_step.csv)
and writes paper/figures/scale.pdf.
Usage: python3 paper/scripts/plot_scale.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parents[1]
TABLE = PAPER / "data" / "scale" / "scale_by_step.csv"
OUT = PAPER / "figures" / "scale.pdf"
MUTED = "#888888"
LOSSES = [("align", "ours, $\\mathcal{L}_{\\mathrm{align}}$", "#0072B2", "o"),
          ("contrastive", "ours, $\\mathcal{L}_{\\mathrm{contrastive}}$", "#CC79A7", "s")]


SIZES = [("64", ":", "3+3, width 64"), ("128", "--", "3+3, width 128"), ("256", "-", "6+6, width 256")]


def load():
    """{(loss, width, metric): [(stop in k, value)]}."""
    data = defaultdict(list)
    with open(TABLE) as f:
        for r in csv.DictReader(f):
            data[(r["loss"], r["width"], r["metric"])].append((int(r["stop_k"]), float(r["value"])))
    return {k: sorted(v) for k, v in data.items()}


def main():
    data = load()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, metric, name in zip(axes, ("mase", "crps"), ("GM-MASE", "GM-CRPS")):
        for loss, label, colour, marker in LOSSES:
            for width, style, size in SIZES:
                ax.plot(*zip(*data[(loss, width, metric)]), color=colour, ls=style, lw=1.3,
                        marker=marker, ms=3.5, label=f"{label}, {size}")
        ax.set_xticks([10, 20, 40, 60, 80])
        ax.set_xlabel("training step (thousands)", fontsize=7)
        ax.set_ylabel(f"{name} (lower is better)", fontsize=7)
        ax.tick_params(labelsize=6, colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
