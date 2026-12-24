"""The figures of Appendix D: the scores on each GIFT-Eval term (short, medium,
long) along training.

Reads paper/data/horizon/gm_by_term.csv (from paper/scripts/horizon_scores.py)
and writes:
  paper/figures/horizon_models.pdf: GM-MASE and GM-CRPS of the models of
    Table 1 on each term, at each scored stop.
  paper/figures/horizon_ablations_mase.pdf, horizon_ablations_crps.pdf: the
    gap between each ablation and the mean of the two training runs of the
    reference, on each term, at each scored stop.
Usage: python3 paper/scripts/plot_horizon.py          (the figures of the first version)
       python3 paper/scripts/plot_horizon.py --v2     (horizon_models.pdf of this version)

--v2 reads paper/data/timestral_backbone/scores_by_step.csv (context 32,768) and draws the
models of Table 1 of this version: our model with L_align and with the single contrastive
loss, and the two Timestral references of width 256.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent
TABLE = PAPER / "data" / "horizon" / "gm_by_term.csv"
FIGURES = PAPER / "figures"
TERMS = ["short", "medium", "long"]
METRICS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
MUTED = "#888888"
# The colours of Figures 7 and 8: (series of the table, label, colour, line, marker)
MODELS = [
    ("Moirai-style, value space", "Moirai-style, value space (width 384)", "#D55E00", "-", "s"),
    ("Reference, seed 1", "ours, seed 1", "#0072B2", "-", "o"),
    ("Reference, seed 2", "ours, seed 2", "#0072B2", "--", "o"),
    ("Single contrastive loss", "ours, single contrastive loss", "#CC79A7", "-", "^"),
]
# Okabe-Ito, one colour for each term
TERM_COLOURS = {"short": "#009E73", "medium": "#E69F00", "long": "#56B4E9"}
REFERENCES = ("Reference, seed 1", "Reference, seed 2")
MATH = {"L_rep": r"$\mathcal{L}_{\mathrm{rep}}$", "L_align": r"$\mathcal{L}_{\mathrm{align}}$",
        "on e": "on $e$", "on h": "on $h$"}


def load():
    data = defaultdict(dict)
    order = []
    with open(TABLE) as f:
        for r in csv.DictReader(f):
            if r["series"] not in order:
                order.append(r["series"])
            data[(r["series"], r["term"])][int(r["stop_k"])] = r
    return data, order


def math_label(name):
    for text, tex in MATH.items():
        name = name.replace(text, tex)
    return name


def style():
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False,
                         "axes.spines.right": False})


def plot_models(data):
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True)
    for row, (column, name) in enumerate(METRICS):
        for col, term in enumerate(TERMS):
            ax = axes[row, col]
            for series, label, colour, line, marker in MODELS:
                points = sorted(data[(series, term)].items())
                ax.plot([k for k, _ in points], [float(r[column]) for _, r in points],
                        color=colour, ls=line, lw=1.2, marker=marker, ms=2.8, label=label)
            if column == "gm_mase":
                ax.axhline(1.0, color=MUTED, lw=0.8, ls=":", label="seasonal naive")
            ax.set_title(f"{term} term", fontsize=7.5)
            ax.set_xlim(0, 172)
            ax.tick_params(labelsize=6, colors=MUTED)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            if col == 0:
                ax.set_ylabel(f"{name} (lower is better)", fontsize=7)
            if row == 1:
                ax.set_xlabel("training step (thousands)", fontsize=7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIGURES / "horizon_models.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


def plot_ablations(data, order, column, name):
    ablations = [s for s in order if s not in REFERENCES
                 and s not in [m[0] for m in MODELS]]
    rows = (len(ablations) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(7.0, 1.45 * rows), sharex=True)
    axes = axes.ravel()
    for ax, series in zip(axes, ablations):
        for term in TERMS:
            stops = sorted(data[(series, term)])
            reference = [sum(float(data[(ref, term)][k][column]) for ref in REFERENCES) / 2
                         for k in stops]
            gaps = [float(data[(series, term)][k][column]) - m
                    for k, m in zip(stops, reference)]
            ax.plot(stops, gaps, color=TERM_COLOURS[term], lw=1.1, marker="o", ms=2,
                    label=f"{term} term")
        ax.axhline(0.0, color=MUTED, lw=0.7, ls="--")
        ax.set_title(math_label(series), fontsize=7)
        ax.set_xlim(0, 172)
        ax.tick_params(labelsize=5.5, colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    for ax in axes[len(ablations):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center", frameon=False, fontsize=7,
                    title=f"{name} gap to the reference", title_fontsize=7)
    for ax in axes[-3:]:
        ax.set_xlabel("training step (thousands)", fontsize=6.5)
    fig.tight_layout()
    out = FIGURES / f"horizon_ablations_{column[3:]}.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


V2_TABLE = PAPER / "data" / "timestral_backbone" / "scores_by_step.csv"
V2_MODELS = [
    ("Timestral w256 12L", "Timestral, width 256, 12 layers", "#E69F00", "-", "X"),
    ("Timestral w256 6L", "Timestral, width 256, 6 layers", "#D55E00", "-", "P"),
    ("[contrastive]", "ours, $\\mathcal{L}_{\\mathrm{contrastive}}$", "#CC79A7", "-", "s"),
    ("[E+Lrep]", "ours, $\\mathcal{L}_{\\mathrm{align}}$", "#0072B2", "-", "o"),
]


def load_v2(context=32768):
    """{(code, term): {stop_k: {"gm_mase": value, "gm_crps": value}}} of scores_by_step.csv."""
    data = defaultdict(lambda: defaultdict(dict))
    with open(V2_TABLE) as f:
        for r in csv.DictReader(f):
            if int(r["context"]) == context:
                data[(r["code"], r["term"])][int(r["stop_k"])]["gm_" + r["metric"]] = r["value"]
    return data


def plot_models_v2(data):
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True)
    for row, (column, name) in enumerate(METRICS):
        for col, term in enumerate(TERMS):
            ax = axes[row, col]
            for series, label, colour, line, marker in V2_MODELS:
                points = sorted(data[(series, term)].items())
                ax.plot([k for k, _ in points], [float(r[column]) for _, r in points],
                        color=colour, ls=line, lw=1.2, marker=marker, ms=2.8, label=label)
            ax.set_title(f"{term} term", fontsize=7.5)
            ax.set_xticks([10, 20, 40, 60, 80])
            ax.set_xlim(5, 85)
            ax.tick_params(labelsize=6, colors=MUTED)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            if col == 0:
                ax.set_ylabel(f"{name} (lower is better)", fontsize=7)
            if row == 1:
                ax.set_xlabel("training step (thousands)", fontsize=7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=4, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIGURES / "horizon_models.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


def main():
    import sys
    style()
    if "--v2" in sys.argv[1:]:
        plot_models_v2(load_v2())
        return
    data, order = load()
    plot_models(data)
    for column, name in METRICS:
        plot_ablations(data, order, column, name)


if __name__ == "__main__":
    main()
