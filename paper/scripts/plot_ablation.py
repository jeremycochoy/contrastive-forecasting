"""The verdicts and the figures of the ablation of this version (sec:ablation, app:ablation-curves,
app:horizon).

Reads paper/data/ablation/scores_by_step.csv and log_sums.csv (paper/scripts/ablation_scores.py).

Noise of one training (L_align only): the gap between the two trainings of the reference at
80,000 steps, for each metric (the user: the noise is measured at the end of training). The
reference of L_contrastive has one training (the user, 2026-12-23: its second seed waits for more
seeds), so its figures have no band and no bold.
Best stop of a run: its stop with the lowest GM-MASE, for both metrics (as in the first version).
Certainty that a row is worse: the share of 100,000 draws of the 23 GIFT-Eval datasets, with
replacement (a dataset keeps all its configurations, and the 6 M4 sets are one dataset), in
which the row is above its reference (for L_align, the mean of the two training runs, and for
seed 2, seed 1). A draw selects the best stop of each run again. It gives the effect of the
choice of the datasets, not the effect of a second training run.
A run with no 80k score yet is only in the step figures.

Writes:
  paper/data/ablation/verdicts.csv
  paper/figures/ablation_v2_{mase,crps}_best.pdf      rows of tab:ablation, at 80k and at the best stop
  paper/figures/ablation_v2_contrastive_best.pdf      rows of tab:ablation-contrastive, both metrics
  paper/figures/ablation_v2_{mase,crps}_steps.pdf     each row at each stop, against its reference
  paper/figures/horizon_ablations_v2_{mase,crps}.pdf  the gap of each row to its reference, by term
Usage: python3 paper/scripts/plot_ablation.py
"""
import csv
import math
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PAPER = Path(__file__).resolve().parent.parent
DATA = PAPER / "data" / "ablation"
FIGURES = PAPER / "figures"
STOPS, END = [10, 20, 40, 80], 80
DRAWS, SEED = 100_000, 513
METRICS = [("mase", "GM-MASE"), ("crps", "GM-CRPS")]
TERMS = ["short", "medium", "long"]
REFS = {"align": ("ref", "ref_seed2"), "contrastive": ("cref",)}
TITLES = {"align": r"Ablations of our model with $\mathcal{L}_{\mathrm{align}}$",
          "contrastive": r"Ablations of our model with $\mathcal{L}_{\mathrm{contrastive}}$"}
CLIP = 1.0            # a run above seasonal naive at 80k (student targets) sits at the right edge, with its score
INK, REF_HUE, ROW_HUE, GRID = "#191919", "#8c8c8c", "#257de0", "#e6e6e6"
TERM_COLOURS = {"short": "#009E73", "medium": "#E69F00", "long": "#56B4E9"}
REF_Y, PART_GAP = -2.0, 1.0
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.edgecolor": INK, "axes.labelcolor": INK})


def load():
    """(meta {key: (table, part, label)} in table order, scores {(key, stop): {column: value}},
    log sums {(key, stop, metric): {dataset: (sum, configurations)}})."""
    meta, scores, sums = {}, {}, {}
    with open(DATA / "scores_by_step.csv") as f:
        for r in csv.DictReader(f):
            meta.setdefault(r["key"], (r["table"], r["part"], r["label"]))
            scores[(r["key"], int(r["stop_k"]))] = {k: float(v) for k, v in r.items()
                                                     if k.startswith(("gm_", "mase_", "crps_"))}
    with open(DATA / "log_sums.csv") as f:
        for r in csv.DictReader(f):
            sums.setdefault((r["key"], int(r["stop_k"]), r["metric"]), {})[r["dataset"]] = (
                float(r["log_sum"]), int(r["configs"]))
    return meta, scores, sums


def bootstrap(meta, scores, sums):
    """{metric: array (key, stop, draw)} of the GM scores. Draw 0 is the data itself. NaN: no score."""
    keys = list(meta)
    names = sorted({d for v in sums.values() for d in v})
    counts = np.array([next(v[d][1] for v in sums.values() if d in v) for d in names], float)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=DRAWS).astype(float)
    w = np.vstack([np.ones(len(names)), w])
    out = {}
    for m, _ in METRICS:
        s = np.full((len(keys), len(STOPS), len(names)), np.nan)
        for i, key in enumerate(keys):
            for j, k in enumerate(STOPS):
                if (key, k, m) in sums:
                    s[i, j] = [sums[(key, k, m)][d][0] for d in names]
        # The missing stops are NaN, and the BLAS of macOS warns on them and on nothing: errstate.
        # Checked 2026-12-23: the scores equal a direct sum to 1e-15, and none is infinite.
        with np.errstate(all="ignore"):
            out[m] = np.exp(np.einsum("ksd,nd->ksn", s, w) / (w @ counts))
        for i, key in enumerate(keys):     # draw 0 gives back the scores of the 97 configurations
            for j, k in enumerate(STOPS):
                if (key, k) in scores:
                    assert abs(out[m][i, j, 0] - scores[(key, k)][f"gm_{m}"]) < 2e-6, (key, k, m)
    return keys, out


def percent(x):
    value = 100 * x
    if value > 99.9 or value < 0.1:
        return ">99.9 %" if value > 99.9 else "<0.1 %"
    return f"{value:.1f} %" if value > 95 or value < 5 else f"{value:.0f} %"


def verdicts(meta, keys, out):
    """One dict per run and metric: its score at 80k and at its best stop, its gap to its
    reference, the certainty that it is worse, and (L_align) whether the gap is above the noise."""
    filled = np.where(np.isnan(out["mase"]), np.inf, out["mase"])
    best = filled.argmin(axis=1)                                   # (key, draw), by GM-MASE

    def at(m, i, place):
        v = out[m][i]
        return v[STOPS.index(END)] if place == "end" else np.take_along_axis(v, best[i][None, :], 0)[0]

    lines = []
    for table, refs in REFS.items():
        ri = [keys.index(r) for r in refs]
        for m, _ in METRICS:
            noise = abs(out[m][ri[0], -1, 0] - out[m][ri[1], -1, 0]) if len(ri) == 2 else None
            if noise is not None:
                largest = np.nanmax(np.abs(out[m][ri[0], :, 0] - out[m][ri[1], :, 0]))
                assert abs(largest - noise) < 1e-12, (f"{m}: the largest seed gap ({largest:.4f}) is not at 80k "
                                                      f"({noise:.4f}): fix the captions of the ablation figures")
            for i, key in enumerate(keys):
                if meta[key][0] != table or np.isnan(out[m][i, -1, 0]):
                    continue
                line = dict(table=table, key=key, label=meta[key][2], metric=m,
                            best_stop_k=STOPS[best[i, 0]], noise="" if noise is None else f"{noise:.6f}")
                for place in ("end", "best"):
                    ref = np.mean([at(m, r, place) for r in ri], axis=0)
                    mine = at(m, i, place)
                    line[f"at_{place}"] = f"{mine[0]:.6f}"
                    line[f"reference_{place}"] = f"{ref[0]:.6f}"
                    if key == refs[0]:
                        line[f"certainty_{place}"] = ""
                    elif key in refs:                              # seed 2 against seed 1
                        line[f"certainty_{place}"] = f"{(mine > at(m, ri[0], place)).mean():.5f}"
                    else:
                        line[f"certainty_{place}"] = f"{(mine > ref).mean():.5f}"
                    gap = mine[0] - ref[0]
                    line[f"gap_{place}"] = f"{gap:+.6f}"
                    line[f"outside_{place}"] = "" if noise is None or key in refs else str(abs(gap) > noise)
                lines.append(line)
    with open(DATA / "verdicts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    return {(l["key"], l["metric"]): l for l in lines}


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=7)


def wrap(label):
    """A long label on two lines, after its comma. A math part counts as 4 characters."""
    visible = len(re.sub(r"\$[^$]*\$", "xxxx", label))
    return label.replace(", ", ",\n", 1) if visible > 30 and ", " in label else label


def outliers(v, keys, metric):
    """The runs above seasonal naive at the end of training: they sit at the right edge."""
    return {k for k in keys if float(v[(k, metric)]["at_end"]) > CLIP}


def limits(values, extra=()):
    """x limits of the values (the outliers left out) and of the extra points, with a margin."""
    inside = list(values) + list(extra)
    lo, hi = min(inside), max(inside)
    pad = 0.06 * (hi - lo)
    return lo - pad, hi + pad


def column(ax, x, header, texts):
    ax.text(x, 1.01, header, transform=ax.transAxes, color=INK, fontsize=6.8, ha="center", va="bottom")
    for y, text, weight in texts:
        ax.text(x, y, text, transform=ax.get_yaxis_transform(), color=INK, fontsize=7, ha="center",
                va="center", fontweight=weight)


def dot(ax, base, value, y, xlim):
    """The line from the reference and the dot of one row. A score beyond the axis sits at its edge."""
    if value > xlim[1]:
        x = xlim[1]
        ax.plot([base, x], [y, y], color=ROW_HUE, lw=1.4, zorder=2)
        ax.plot(x, y, ">", color=ROW_HUE, ms=5.5, zorder=5, clip_on=False)
        ax.text(x - 0.03 * (xlim[1] - xlim[0]), y - 0.45, f"{value:.2f}", color=ROW_HUE, fontsize=6.5,
                ha="right", va="center")
    else:
        ax.plot([base, value], [y, y], color=ROW_HUE, lw=1.4, zorder=2)
        ax.plot(value, y, "o", color=ROW_HUE, ms=5, mec="white", mew=1.0, zorder=5)


def positions(keys, meta, parts):
    ys, y, last = {}, 0.0, None
    for key in keys:
        if parts and last is not None and meta[key][1] != last:
            y += PART_GAP
        ys[key], y, last = y, y + 1.0, meta[key][1]
    return ys


def figure_align_best(meta, v, metric, name):
    refs = REFS["align"]
    keys = [k for k in meta if meta[k][0] == "align" and k not in refs and (k, metric) in v]
    ys = positions(keys, meta, parts=True)
    noise = float(v[(refs[0], metric)]["noise"])
    far = outliers(v, keys, metric)
    values = [float(v[(k, metric)][f"at_{p}"]) for k in keys + list(refs) if k not in far for p in ("end", "best")]
    means = [float(v[(refs[0], metric)][f"reference_{p}"]) for p in ("end", "best")]
    xlim = limits(values, [m + s * noise for m in means for s in (-1, 1)])
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 4.9), sharey=True)
    titles = {"end": "At the end of training\n(80k steps)", "best": "At the best stop\n(lowest GM-MASE)"}
    for ax, place in zip(axes, ("end", "best")):
        mean = float(v[(refs[0], metric)][f"reference_{place}"])
        ax.axvspan(mean - noise, mean + noise, color=REF_HUE, alpha=0.2, lw=0, zorder=0)
        ax.axvline(mean, color=REF_HUE, lw=1.3, zorder=1)
        ax.plot(float(v[(refs[0], metric)][f"at_{place}"]), REF_Y, "o", color=REF_HUE, ms=4.5, zorder=4)
        ax.plot(float(v[(refs[1], metric)][f"at_{place}"]), REF_Y, "o", mfc="none", mec=REF_HUE, mew=1.3,
                ms=7.5, zorder=3)
        texts = [(REF_Y, "seed 2:\n" + percent(float(v[(refs[1], metric)][f"certainty_{place}"])), "normal")]
        for key in keys:
            line = v[(key, metric)]
            dot(ax, mean, float(line[f"at_{place}"]), ys[key], xlim)
            weight = "bold" if line[f"outside_{place}"] == "True" else "normal"
            texts.append((ys[key], percent(float(line[f"certainty_{place}"])), weight))
        column(ax, 1.2, "certainty\nit is worse", texts)
        if place == "best":
            stops = [(ys[k], f"{v[(k, metric)]['best_stop_k']}k", "normal") for k in keys]
            both = ", ".join(f"{v[(r, metric)]['best_stop_k']}k" for r in refs)
            column(ax, 1.55, "best\nstop", stops + [(REF_Y, both, "normal")])
        ax.set_title(titles[place], color=INK, fontsize=8)
        ax.set_xlabel(f"{name} (lower is better)")
        ax.set_xlim(*xlim)
        style(ax)
    axes[0].set_yticks([REF_Y, *ys.values()], ["Reference, seeds 1 and 2"] + [wrap(meta[k][2]) for k in ys])
    axes[0].set_ylim(max(ys.values()) + 0.7, REF_Y - 0.7)
    for part in dict.fromkeys(meta[k][1] for k in keys):
        first = min(ys[k] for k in keys if meta[k][1] == part)
        axes[0].text(-0.02, first - 0.85, part, transform=axes[0].get_yaxis_transform(), color=INK,
                     fontsize=7.5, fontweight="bold", ha="right", va="center")
    dotstyle = dict(ls="", marker="o", color=REF_HUE)
    fig.legend(handles=[
        Line2D([], [], label="reference, seed 1", ms=4.5, **dotstyle),
        Line2D([], [], label="reference, seed 2", ms=7.5, mfc="none", mew=1.3, **dotstyle),
        Line2D([], [], label="mean of the two", color=REF_HUE, lw=1.3),
        Patch(facecolor=REF_HUE, alpha=0.2, label=f"± noise of one training run ({noise:.3f})"),
        Line2D([], [], label="ablation", ls="", marker="o", color=ROW_HUE, ms=5)],
        loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.235, right=0.81, top=0.93, bottom=0.135, wspace=0.5)
    out = FIGURES / f"ablation_v2_{metric}_best.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_contrastive_best(meta, v):
    ref = REFS["contrastive"][0]
    keys = [k for k in meta if meta[k][0] == "contrastive" and k != ref]
    ys = positions(keys, meta, parts=False)
    ry = -1.5
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.6), sharey=True)
    titles = {"end": "At the end of training\n(80k steps)", "best": "At the best stop\n(lowest GM-MASE)"}
    for row, (metric, name) in enumerate(METRICS):
        far = outliers(v, keys, metric)
        values = [float(v[(k, metric)][f"at_{p}"]) for k in keys + [ref] if k not in far for p in ("end", "best")]
        xlim = limits(values)
        for col, place in enumerate(("end", "best")):
            ax = axes[row, col]
            base = float(v[(ref, metric)][f"at_{place}"])
            ax.axvline(base, color=REF_HUE, lw=1.3, zorder=1)
            ax.plot(base, ry, "o", color=REF_HUE, ms=4.5, zorder=4)
            texts = []
            for key in keys:
                line = v[(key, metric)]
                dot(ax, base, float(line[f"at_{place}"]), ys[key], xlim)
                texts.append((ys[key], percent(float(line[f"certainty_{place}"])), "normal"))
            column(ax, 1.2, "certainty\nit is worse" if row == 0 else "", texts)
            if place == "best":
                stops = [(ys[k], f"{v[(k, metric)]['best_stop_k']}k", "normal") for k in keys]
                column(ax, 1.55, "best\nstop" if row == 0 else "",
                       stops + [(ry, f"{v[(ref, metric)]['best_stop_k']}k", "normal")])
            if row == 0:
                ax.set_title(titles[place], color=INK, fontsize=8)
            ax.set_xlabel(f"{name} (lower is better)")
            ax.set_xlim(*xlim)
            style(ax)
    axes[0, 0].set_yticks([ry, *ys.values()], ["Reference (one training run)"] + [wrap(meta[k][2]) for k in ys])
    axes[0, 0].set_ylim(max(ys.values()) + 0.7, ry - 0.7)
    fig.legend(handles=[Line2D([], [], label="reference", ls="", marker="o", color=REF_HUE, ms=4.5),
                        Line2D([], [], label="ablation", ls="", marker="o", color=ROW_HUE, ms=5)],
               loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.25, right=0.81, top=0.93, bottom=0.13, wspace=0.5, hspace=0.5)
    out = FIGURES / "ablation_v2_contrastive_best.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def step_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(STOPS, [f"{k}k" for k in STOPS])
    ax.minorticks_off()
    ax.set_xlim(8.5, 94)
    ax.tick_params(colors=INK, labelsize=6)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def series(scores, key, column):
    points = [(k, scores[(key, k)][column]) for k in STOPS if (key, k) in scores]
    return [p[0] for p in points], [p[1] for p in points]


def block(sub, meta, scores, table, draw, own_scale, legend):
    """One panel per ablation of a table (4 columns). draw(ax, key) draws a panel and returns its
    values. The panels outside own_scale share the y range of their values. An empty slot holds
    the legend."""
    refs = REFS[table]
    keys = [k for k in meta if meta[k][0] == table and k not in refs]
    ncols = 4
    nrows = -(-(len(keys) + (1 if legend else 0)) // ncols)
    axes = sub.subplots(nrows, ncols, sharex=True, squeeze=False).ravel()
    shared = []
    for ax, key in zip(axes, keys):
        values = draw(ax, key)
        if key not in own_scale:
            shared.append((ax, values))
        ax.set_title(wrap(meta[key][2]), color=INK, fontsize=7)
        step_axis(ax)
    if shared:
        lo = min(min(vals) for _, vals in shared)
        hi = max(max(vals) for _, vals in shared)
        pad = 0.06 * (hi - lo)
        for ax, _ in shared:
            ax.set_ylim(lo - pad, hi + pad)
    for ax in axes[len(keys):]:
        ax.axis("off")
    for col in range(ncols):
        filled = [i for i in range(col, len(keys), ncols)]
        if filled:
            axes[filled[-1]].xaxis.set_tick_params(labelbottom=True)
    sub.suptitle(TITLES[table], color=INK, fontsize=8, x=0.01, ha="left")
    if legend:
        axes[-1].legend(handles=legend, loc="center", frameon=False, fontsize=6.8)


def figure_steps(meta, scores, metric, name):
    column = f"gm_{metric}"

    def draw(ax, key):
        table = meta[key][0]
        refs = REFS[table]
        values = []
        k1, v1 = series(scores, refs[0], column)
        ax.plot(k1, v1, color=REF_HUE, lw=1.2, marker="o", ms=2.5)
        values += v1
        if len(refs) == 2:
            k2, v2 = series(scores, refs[1], column)
            ax.plot(k2, v2, color=REF_HUE, lw=1.0, ls="--", marker="o", ms=2.5, mfc="white")
            both = [k for k in k1 if k in k2]
            ax.fill_between(both, [min(scores[(refs[0], k)][column], scores[(refs[1], k)][column]) for k in both],
                            [max(scores[(refs[0], k)][column], scores[(refs[1], k)][column]) for k in both],
                            color=REF_HUE, alpha=0.25, lw=0, zorder=0)
            values += v2
        k, vals = series(scores, key, column)
        ax.plot(k, vals, color=ROW_HUE, lw=1.4, marker="o", ms=3)
        return values + vals

    student = {k for k in meta if "Student" in meta[k][2] or "No EMA teacher" in meta[k][2]}
    legend = [Line2D([], [], color=REF_HUE, lw=1.2, marker="o", ms=2.5, label="reference, seed 1"),
              Line2D([], [], color=REF_HUE, lw=1.0, ls="--", marker="o", ms=2.5, mfc="white",
                     label=r"reference, seed 2 ($\mathcal{L}_{\mathrm{align}}$)"),
              Patch(facecolor=REF_HUE, alpha=0.25, label="range of the two seeds"),
              Line2D([], [], color=ROW_HUE, lw=1.4, marker="o", ms=3, label="ablation")]
    fig = plt.figure(figsize=(6.9, 8.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[4.0, 2.05], hspace=0.04)
    block(top, meta, scores, "align", draw, student, None)
    block(bottom, meta, scores, "contrastive", draw, student, legend)
    fig.supxlabel("training step (log scale)", fontsize=7.5, color=INK)
    fig.supylabel(f"{name} (lower is better)", fontsize=7.5, color=INK)
    out = FIGURES / f"ablation_v2_{metric}_steps.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_horizon(meta, scores, metric, name):
    def draw(ax, key):
        refs = REFS[meta[key][0]]
        values = []
        for term in TERMS:
            column = f"{metric}_{term}"
            stops = [k for k in STOPS if (key, k) in scores and all((r, k) in scores for r in refs)]
            gaps = [scores[(key, k)][column] - sum(scores[(r, k)][column] for r in refs) / len(refs)
                    for k in stops]
            ax.plot(stops, gaps, color=TERM_COLOURS[term], lw=1.1, marker="o", ms=2.2)
            values += gaps
        ax.axhline(0.0, color=REF_HUE, lw=0.7, ls="--")
        return values

    everyone = set(meta)                      # each panel has its own scale
    legend = [Line2D([], [], color=TERM_COLOURS[t], lw=1.1, marker="o", ms=2.2, label=f"{t} term")
              for t in TERMS] + [Line2D([], [], color=REF_HUE, lw=0.7, ls="--", label="reference")]
    fig = plt.figure(figsize=(6.9, 8.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[4.0, 2.05], hspace=0.04)
    block(top, meta, scores, "align", draw, everyone, None)
    block(bottom, meta, scores, "contrastive", draw, everyone, legend)
    fig.supxlabel("training step (log scale)", fontsize=7.5, color=INK)
    fig.supylabel(f"{name} gap to the reference (above 0: worse)", fontsize=7.5, color=INK)
    out = FIGURES / f"horizon_ablations_v2_{metric}.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    meta, scores, sums = load()
    keys, out = bootstrap(meta, scores, sums)
    v = verdicts(meta, keys, out)
    written = [figure_align_best(meta, v, m, n) for m, n in METRICS]
    written.append(figure_contrastive_best(meta, v))
    written += [figure_steps(meta, scores, m, n) for m, n in METRICS]
    written += [figure_horizon(meta, scores, m, n) for m, n in METRICS]
    for path in written:
        print("wrote", path.relative_to(PAPER))
    print("wrote", (DATA / "verdicts.csv").relative_to(PAPER))


if __name__ == "__main__":
    main()
