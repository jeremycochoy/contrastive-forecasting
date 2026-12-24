"""The LDA views of the latents of 4 models on the GIFT-Eval validation windows (Results,
Figure fig:latent-lda).

    python3 scripts/plot_latent_lda.py      # data/latent_classification/lda_points.csv -> figures/latent_lda.pdf

Each panel shows the windows of the held-out half of the series in the first 2 linear
discriminants of an LDA that the other half fits (latent_metrics.lda_view of
contrastive-forecasting, report 2026-12-21_latent_comparison). Row 1: the domain. Row 2: the
frequency, in 7 groups. One color and one marker for each class, as in that report. Below each
panel: its score, the balanced accuracy a of the LDA on the held-out half adjusted for chance as in
Table tab:latent-probes: (a - 1/K) / (1 - 1/K), with K the classes of the panel.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PAPER = Path(__file__).resolve().parent.parent
DATA = PAPER / "data" / "latent_classification"
OUT = PAPER / "figures" / "latent_lda.pdf"

MODELS = (("L_align", r"Ours, $\mathcal{L}_{\mathrm{align}}$"),
          ("L_contrastive", r"Ours, $\mathcal{L}_{\mathrm{contrastive}}$"),
          ("Timestral, our run", "Timestral, 6 layers"),
          ("Timestral-5M, released", "Timestral-5M, released"))
DOMAINS = ("Econ/Fin", "Energy", "Healthcare", "Nature", "Sales", "Transport", "Web/CloudOps")
FREQUENCIES = (("10S", "10 seconds"), ("5T, 10T, 15T", "5 to 15 minutes"), ("H", "hourly"), ("D", "daily"),
               ("W", "weekly"), ("M", "monthly"), ("Q, A", "quarterly, yearly"))
ROWS = (("domain", "Domain", [(d, d) for d in DOMAINS]), ("frequency", "Frequency", list(FREQUENCIES)))
# The 7 hues and markers of the views of the report (its palette passes the color-blind checks with the markers).
HUES = ("#257de0", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
MUTED = "#555555"


def load():
    points, accuracy = defaultdict(list), {}
    with open(DATA / "lda_points.csv") as f:
        for r in csv.DictReader(f):
            points[(r["model"], r["label"])].append((r["class"], float(r["ld1"]), float(r["ld2"])))
    with open(DATA / "lda_accuracy.csv") as f:
        for r in csv.DictReader(f):
            accuracy[(r["model"], r["label"])] = float(r["balanced_accuracy"])
    return points, accuracy


def panel(ax, rows, classes):
    """The points of one model and one label: the largest class first, so the small ones stay on top."""
    values = np.array([c for c, _, _ in rows])
    xy = np.array([(a, b) for _, a, b in rows])
    order = sorted(range(len(classes)), key=lambda i: -(values == classes[i][0]).sum())
    for i in order:
        keep = values == classes[i][0]
        ax.scatter(xy[keep, 0], xy[keep, 1], s=1.6, c=HUES[i], marker=MARKERS[i], alpha=0.6, linewidths=0,
                   rasterized=True)
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
        ax.spines[side].set_linewidth(0.6)
    ax.set_xticks([]), ax.set_yticks([])
    lo, hi = np.percentile(xy, [0.5, 99.5], axis=0)
    pad = 0.06 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]), ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])


def plot(points, accuracy):
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 5, figsize=(6.6, 3.2), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.9]})
    for r, (label, title, classes) in enumerate(ROWS):
        for c, (key, name) in enumerate(MODELS):
            ax = axes[r, c]
            panel(ax, points[(key, label)], classes)
            k = len({c for c, _, _ in points[(key, label)]})
            adjusted = (accuracy[(key, label)] - 1 / k) / (1 - 1 / k)
            ax.set_xlabel(f"score {adjusted:.2f}", fontsize=7.5, color=MUTED, labelpad=2)
            if r == 0:
                ax.set_title(name, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"by {title.lower()}", fontsize=8, labelpad=3)
        legend = axes[r, 4]
        legend.set_axis_off()
        handles = [Line2D([], [], ls="", marker=MARKERS[i], ms=4, color=HUES[i]) for i in range(len(classes))]
        legend.legend(handles, [shown for _, shown in classes], loc="center left", frameon=False, fontsize=7,
                      title=title, title_fontsize=8, handletextpad=0.2, labelspacing=0.35, borderaxespad=0)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.9)
    fig.savefig(OUT, dpi=300)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    plot(*load())
