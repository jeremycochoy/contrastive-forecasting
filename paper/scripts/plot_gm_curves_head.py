"""GM-MASE against the training step, with each head, for Appendix B.

One panel: our width-320 model at each scored stop, scored with the
forecast head of the paper and with the head without attention of
Appendix B (8 residual blocks on one forecast latent, cf#486 step 4).

Reads paper/data/gm_curves/gm_mase_by_step.csv (sources in its README)
and writes paper/figures/gm_curves_head.pdf.
Usage: python3 paper/scripts/plot_gm_curves_head.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent
TABLE = PAPER / "data" / "gm_curves" / "gm_mase_by_step.csv"
OUT = PAPER / "figures" / "gm_curves_head.pdf"
INK, MUTED = "#222222", "#888888"
# Okabe-Ito, as in plot_gm_curves.py: blue for the forecast head,
# green for the head without attention.
SERIES = [
    ((320, "ours"), "forecast head (transformer)", "#0072B2", "o"),
    ((320, "resblock_head"), "head without attention", "#009E73", "^"),
]


def load(table, column):
    data = defaultdict(list)
    with open(table) as f:
        for r in csv.DictReader(f):
            data[(int(r["width"]), r["series"])].append(
                (int(r["step_k"]), float(r[column])))
    return {k: sorted(v) for k, v in data.items()}


def main():
    data = load(TABLE, "gm_mase")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    for key, label, colour, marker in SERIES:
        ax.plot(*zip(*data[key]), color=colour, lw=1.4, marker=marker, ms=3.5,
                label=label)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls="--", label="seasonal naive")
    ax.set_xlabel("training step (thousands)", fontsize=7)
    ax.set_xlim(0, 172)
    ax.tick_params(labelsize=6, colors=MUTED)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_ylabel("GM-MASE (lower is better)", fontsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(0.97, 0.92))
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
