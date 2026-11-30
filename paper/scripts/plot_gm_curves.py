"""GM-MASE or GM-CRPS against the training step, for the Results section.

One panel: our width-320 model with 6 encoder and 6 forecaster layers
(constant learning rate, no cooldown), the Moirai-style value-space model
at width 384 (cosine schedule), and seasonal naive at 1.

Reads paper/data/gm_curves/gm_<metric>_by_step.csv (sources in its README)
and writes paper/figures/gm_curves.pdf. With --metric crps it writes
paper/figures/gm_curves_crps.pdf.
Usage: python3 paper/scripts/plot_gm_curves.py [--metric mase|crps]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent
# metric: (by-step table, value column, axis label, figure)
METRICS = {
    "mase": (PAPER / "data" / "gm_curves" / "gm_mase_by_step.csv", "gm_mase",
             "GM-MASE (lower is better)", PAPER / "figures" / "gm_curves.pdf"),
    "crps": (PAPER / "data" / "gm_curves" / "gm_crps_by_step.csv", "gm_crps",
             "GM-CRPS (lower is better)", PAPER / "figures" / "gm_curves_crps.pdf"),
}
INK, MUTED = "#222222", "#888888"
# Okabe-Ito, the colours of the radar: blue for ours, vermillion for the
# Moirai-style model. ((width, series) of the by-step table, label, colour, marker)
SERIES = [
    ((384, "moirai_style"), "Moirai-style, value space (width 384)", "#D55E00", "s"),
    ((320, "ours"), "ours (width 320, 6+6 layers)", "#0072B2", "o"),
    ((320, "joint_tau03"), "ours, single contrastive loss", "#CC79A7", "^"),
]


def load(table, column):
    data = defaultdict(list)
    with open(table) as f:
        for r in csv.DictReader(f):
            data[(int(r["width"]), r["series"])].append(
                (int(r["step_k"]), float(r[column])))
    return {k: sorted(v) for k, v in data.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--metric", choices=sorted(METRICS), default="mase")
    table, column, axis_label, out = METRICS[parser.parse_args().metric]
    data = load(table, column)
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
    ax.set_ylabel(axis_label, fontsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(0.97, 0.92))
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
