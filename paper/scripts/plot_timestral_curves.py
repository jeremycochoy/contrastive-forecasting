"""GM-MASE and GM-CRPS against the training step, in two figures.

timestral_curves.pdf: the four Timestral runs (Section "Timestral baselines").
ours_vs_timestral_curves.pdf: our two models and the two Timestral references of width 256
(Section "Results").

Two panels, GM-MASE (left) and GM-CRPS (right), at the context of 32,768 values, at each
scored stop (10k, 20k, 40k, 60k, 80k). The lines: our model with L_align, our model with
the single contrastive loss, and four Timestral runs of the same data and schedule (window
32,768, batch 64, D2Z to step 80,000): width 192 with and without the convolution, and the
two references of width 256 with 6 and 12 layers.

Reads paper/data/timestral_backbone/scores_by_step.csv (sources in its README) and writes
paper/figures/timestral_curves.pdf.
Usage: python3 paper/scripts/plot_timestral_curves.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent
TABLE = PAPER / "data" / "timestral_backbone" / "scores_by_step.csv"
OUT = PAPER / "figures" / "timestral_curves.pdf"
OUT_OURS = PAPER / "figures" / "ours_vs_timestral_curves.pdf"
CONTEXT = 32768
MUTED = "#888888"
# (code of the table, label, colour, marker). Okabe-Ito colours, solid lines only.
SERIES = [
    ("Timestral 32k", "Timestral, width 192, 8 layers", "#009E73", "^"),
    ("Timestral 32k conv3", "Timestral, width 192, 8 layers, conv", "#56B4E9", "v"),
    ("Timestral 32k conv3 flip", "Timestral, width 192, 8 layers (80k only)", "#009E73", "D"),
    ("Timestral w256 12L", "Timestral, width 256, 12 layers", "#E69F00", "X"),
    ("Timestral w256 6L", "Timestral, width 256, 6 layers", "#D55E00", "P"),
    ("[contrastive]", "ours, $\\mathcal{L}_{\\mathrm{contrastive}}$, 6+6 layers", "#CC79A7", "s"),
    ("[E+Lrep]", "ours, $\\mathcal{L}_{\\mathrm{align}}$, 6+6 layers", "#0072B2", "o"),
]


def load():
    data = defaultdict(list)
    with open(TABLE) as f:
        for r in csv.DictReader(f):
            if int(r["context"]) == CONTEXT and r["term"] == "all":
                data[(r["code"], r["metric"])].append((int(r["stop_k"]), float(r["value"])))
    return {k: sorted(v) for k, v in data.items()}


def plot(data, series, out):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, metric, name in zip(axes, ("mase", "crps"), ("GM-MASE", "GM-CRPS")):
        for code, label, colour, marker in series:
            points = data[(code, metric)]
            ax.plot(*zip(*points), color=colour, lw=1.4, marker=marker, ms=3.5, label=label)
        ax.set_xlabel("training step (thousands)", fontsize=7)
        ax.set_ylabel(f"{name} (lower is better)", fontsize=7)
        ax.set_xticks([10, 20, 40, 60, 80])
        ax.set_xlim(5, 85)
        ax.tick_params(labelsize=6, colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], frameon=False, fontsize=6.5, loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# The width-192 run with the convolution and the sign flip has its score at context 32,768
# only after 80k steps (data/gift_eval/timestral_w192_8l_80k.csv against seasonal_naive.csv).
FLIP_80K = {"mase": 0.7634, "crps": 0.5257}


def main():
    data = load()
    for metric, value in FLIP_80K.items():
        data[("Timestral 32k conv3 flip", metric)] = [(80, value)]
    by_code = {s[0]: s for s in SERIES}
    plot(data, [by_code[c] for c in ("Timestral 32k", "Timestral 32k conv3",
                                     "Timestral w256 12L", "Timestral w256 6L")], OUT)
    plot(data, [by_code[c] for c in ("Timestral 32k conv3 flip", "Timestral w256 12L",
                                     "Timestral w256 6L", "[contrastive]", "[E+Lrep]")], OUT_OURS)


if __name__ == "__main__":
    main()
