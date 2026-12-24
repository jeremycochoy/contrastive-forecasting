"""Radar of the relative MASE per GIFT-Eval dataset, for the Results section.

Reads the per-config tables in paper/data/gift_eval/ (97 configs each) and
writes paper/figures/gift_eval_radar.png. The value of a dataset is the
geometric mean, over its configs, of the MASE of the model divided by the
MASE of seasonal naive. The legend gives the GM-MASE over the 97 configs.
The models (default --models v2): our model with the Timestral blocks (width
256, 6 encoder and 6 forecaster layers) with L_align and with the single
contrastive loss, and the two Timestral references of width 256 with 6 and 12
layers, all at step 80,000 and the context of 32,768 values. --models paper
draws the models of the first version: our width-320 model, the joint-loss run
at its best stop (125k), and the Moirai-style model at width 384.
With --metric crps: the same for the CRPS
(``mean_weighted_sum_quantile_loss``), in paper/figures/gift_eval_radar_crps.png.
--models 6p6 draws the joint-loss run at 166k in place of its best stop.

Usage: python3 paper/scripts/plot_gift_eval_radar.py [--metric mase|crps] [--models paper|6p6]
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent.parent
DATA = PAPER / "data" / "gift_eval"
# metric: (column, name of the geometric mean, figure, radial ticks, radial limits, model set)
METRICS = {
    "mase": ("eval_metrics/MASE[0.5]", "GM-MASE", PAPER / "figures" / "gift_eval_radar.png",
             [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], (0.55, 5.4), "v2"),
    "crps": ("eval_metrics/mean_weighted_sum_quantile_loss", "GM-CRPS",
             PAPER / "figures" / "gift_eval_radar_crps.png",
             [0.25, 0.5, 0.75, 1.0, 1.5, 2.0], (0.22, 2.7), "v2"),
}

# (table, legend label, colour, line style, line width)
PAPER_MODELS = [
    ("value_space_w384_166k", "Moirai-style, width 384 (14.4M)", "#D55E00", "-", 1.7),
    ("ours_w320e6f6_seed1_166k", "Ours, width 320, 6+6 layers (15.5M)", "#0072B2", "-", 1.7),
    # The joint loss (the Results extra), at its best stop (125k; the others are at 166k).
    ("ours_w320e6f6_joint_tau03_125k", "Ours, single contrastive loss, width 320 (15.5M), best stop",
     "#CC79A7", "-", 1.7),
]
# The models of the current version: step 80,000, context 32,768 (paper/data/gift_eval/README.md).
V2_MODELS = [
    ("timestral_w256_12l_80k", "Timestral, width 256, 12 layers (12.7M)", "#E69F00", "-", 1.7),
    ("timestral_w256_6l_80k", "Timestral, width 256, 6 layers (6.9M)", "#D55E00", "-", 1.7),
    ("ours_v2_contrastive_80k", "Ours, $\\mathcal{L}_{\\mathrm{contrastive}}$, 6+6 layers (11.5M)", "#CC79A7", "-", 1.7),
    ("ours_v2_align_80k", "Ours, $\\mathcal{L}_{\\mathrm{align}}$, 6+6 layers (11.5M)", "#0072B2", "-", 1.7),
]
# Drawn in grey behind the models of a set, and left out of the order of the datasets.
# The released Timestral-5M is scored at context 8,192 (data/gift_eval/README.md).
BACKGROUND = {"v2": [("timestral_5m_released", "Timestral-5M, released (context 8,192)", "#7a7a7a", "-", 1.6)]}
# The Timestral runs of Table tab:timestral with our data, at 80k, context 32,768 (Section sec:timestral).
TIMESTRAL_MODELS = [
    ("timestral_w192_8l_8heads_80k", "Width 192, 8 heads of 24 (5.2M)", "#56B4E9", "-", 1.7),
    ("timestral_w192_8l_conv3_80k", "Width 192, with the convolution (5.2M)", "#0072B2", "-", 1.7),
    ("timestral_w192_8l_80k", "Width 192, and the sign flip (5.2M)", "#009E73", "-", 1.7),
    ("timestral_w256_6l_80k", "Width 256, 6 layers (6.9M)", "#D55E00", "-", 1.7),
    ("timestral_w256_12l_80k", "Width 256, 12 layers (12.7M)", "#E69F00", "-", 1.7),
]
BACKGROUND["timestral"] = BACKGROUND["v2"]
# A model set with its own figures, in place of those of METRICS.
SET_OUT = {("timestral", "mase"): PAPER / "figures" / "timestral_radar.png",
           ("timestral", "crps"): PAPER / "figures" / "timestral_radar_crps.png"}
MODEL_SETS = {"v2": V2_MODELS, "timestral": TIMESTRAL_MODELS, "paper": PAPER_MODELS, "6p6": [
    ("ours_w320e6f6_seed1_166k", "Ours, 6+6 layers, width 320 (15.5M)", "#0072B2", "-", 1.7),
    ("ours_w320e6f6_joint_tau03_166k", "Ours, single contrastive loss, 6+6 layers, width 320 (15.5M)",
     "#56B4E9", "-", 1.7),
    ("value_space_w384_166k", "Moirai-style, width 384 (14.4M)", "#D55E00", "-", 1.7)]}


def read_metric(name, column):
    """{config: value of the metric column} of one table."""
    with open(DATA / f"{name}.csv") as handle:
        return {row["dataset"]: float(row[column]) for row in csv.DictReader(handle)}


def relative_logs(name, naive, column):
    """{config: log of the metric / its seasonal-naive value}."""
    return {cfg: math.log(v / naive[cfg]) for cfg, v in read_metric(name, column).items()}


def geometric_mean(logs):
    return math.exp(sum(logs) / len(logs))


def per_dataset(logs):
    """{dataset: geometric mean over its configs}. The dataset is the part
    of the config name before the first '/'."""
    groups = defaultdict(list)
    for cfg, value in logs.items():
        groups[cfg.split("/")[0]].append(value)
    return {name: geometric_mean(values) for name, values in groups.items()}


def difficulty_order(per_model):
    """Datasets by their mean log value over the models: the hardest at the
    top, the next ones alternate right and left, the easiest at the bottom."""
    names = sorted(set().union(*per_model))
    mean_log = {d: sum(math.log(m[d]) for m in per_model) / len(per_model) for d in names}
    ranked = sorted(names, key=mean_log.get, reverse=True)
    return ranked[:1] + ranked[1::2] + ranked[2::2][::-1]


def style_axes(ax, labels, angles, ticks, limits):
    """Dataset names round the rim, clockwise from the top. Log radius."""
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    for text, angle in zip(ax.get_xticklabels(), angles):
        side = math.sin(angle)
        text.set_horizontalalignment("center" if abs(side) < 0.05 else "left" if side > 0 else "right")
    ax.tick_params(axis="x", pad=10)
    ax.set_rscale("log")
    ax.minorticks_off()
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks], fontsize=7.5, color="dimgrey")
    ax.set_ylim(*limits)
    ax.set_rlabel_position(180 + 180 / len(labels))  # between the two bottom spokes


# The radial ticks and limits of a model set, when they differ from those of METRICS.
SET_AXES = {("v2", "mase"): ([0.5, 0.75, 1.0, 1.5, 2.0], (0.35, 2.2)),
            ("v2", "crps"): ([0.25, 0.5, 0.75, 1.0], (0.17, 1.25)),
            ("timestral", "mase"): ([0.5, 0.75, 1.0, 1.5, 2.0], (0.35, 2.2)),
            ("timestral", "crps"): ([0.25, 0.5, 0.75, 1.0], (0.17, 1.25))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--metric", choices=sorted(METRICS), default="mase")
    parser.add_argument("--models", choices=sorted(MODEL_SETS), default=None)
    a = parser.parse_args(argv)
    column, gm_name, out, ticks, limits, models = METRICS[a.metric]
    ticks, limits = SET_AXES.get((a.models or models, a.metric), (ticks, limits))
    out = SET_OUT.get((a.models or models, a.metric), out)
    background = BACKGROUND.get(a.models or models, [])
    models = MODEL_SETS[a.models or models]
    print("models:", ", ".join(m[0] for m in models))
    naive = read_metric("seasonal_naive", column)
    logs = {name: relative_logs(name, naive, column) for name, *_ in models}
    per_model = [per_dataset(logs[name]) for name, *_ in models]
    labels = difficulty_order(per_model)
    angles = [n / len(labels) * 2 * math.pi for n in range(len(labels))] + [0.0]
    fig, ax = plt.subplots(figsize=(6.2, 6.7), subplot_kw=dict(polar=True))
    for (name, label, colour, style, width), values in zip(models, per_model):
        radii = [values[d] for d in labels]
        score = geometric_mean(list(logs[name].values()))
        ax.plot(angles, radii + radii[:1], style, color=colour, lw=width, marker="o",
                ms=3.5, label=f"{label}: {gm_name} {score:.4f}",
                zorder=4 if label.startswith("Ours") else 3)  # ours above every Moirai-style line
    for name, label, colour, style, width in background:
        values = per_dataset(relative_logs(name, naive, column))
        radii = [values[d] for d in labels]
        score = geometric_mean(list(relative_logs(name, naive, column).values()))
        ax.plot(angles, radii + radii[:1], style, color=colour, lw=width,
                label=f"{label}: {gm_name} {score:.4f}", zorder=1)
    ax.plot(angles, [1.0] * len(angles), ":", color="#2ca02c", lw=1.6,
            label="Seasonal naive: 1", zorder=2)
    style_axes(ax, labels, angles, ticks, limits)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=9, frameon=False)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
