"""Generate 2 figures for the contrastive loss runs with a lower weight on SIGReg on e.

    python3 plot_w4096_weights.py   # from reports/2026-12-01_timestral_backbone/scripts/

Each run is named by its weights: contrastive loss / SIGReg on e / SIGReg on h.

1. plots/scores_w4096.png: full-context GM-MASE (top row) and GM-CRPS (bottom row) for the
   window 4,096 runs (decode b4): all 97 configurations, then the short (55), medium (21) and
   long (21) term configurations, with both Timestral-5M reference scores of each term from
   results/timestral_refs.csv. The scores come from results/scores.csv, and from
   results/<run>/scores.csv for the other runs. The figure omits runs without scores.
   In the panels of all 97 configurations, a band of +/- the noise threshold (0.0186 GM-MASE,
   0.0105 GM-CRPS) surrounds the 4 / 1 / 1 reference line, and another one the line of our
   best Timestral-5M training. The noise thresholds are for the scores of all 97
   configurations, so the term panels have no band. The y limits of each panel come from
   the other lines and bands: the no-teacher run (scores above the scale) appears as its
   marker on the top edge, with its value as a label, and keeps its legend row. At each stop,
   the markers of near-equal values sit side by side (spread_markers), so that each marker
   stays visible. The ticks stay at the stops.
2. plots/loss_parts_w4096_weights.png: the weighted parts of the training loss for the
   6 contrastive loss runs, in 2 rows of 3 panels, averaged in bins on a logarithmic
   step scale. The y-axis range of a panel scales with the weight of its contrastive
   loss, divided by 4 (the weight of the reference): 1/4 for the weight 1, x 5 for the
   weight 20.

The 9 added hues keep the minimum OKLab color differences (Delta E x 100) against each
other and against the 4 other hues of the scores figure:
- 15 for normal vision
- 8 for color vision deficiency (CVD), except #225588 against #8800b8 (7.6) and #cc33cc
  against #257de0 (7.5): the line style and the own marker of each of these runs carry
  the difference
(results/palette_w4096_weights.txt). The 5 tau 2.5 runs with a dashed line and the
matched-negatives run with a dash-dot line each have their own marker. The run with no
representation pair (own marker, dotted line) and its variant with DropKey 0.25 (marker
D, dashed line) reuse #cc33cc, the hue of their control: the 3 runs are one family
(results/palette_w4096_weights.txt). The L_align run with covariates, L_rep weight 1 and
a constant positive (marker 8, dashed line) reuses #040f93, the hue of its baseline
(L_align, marker *, solid line): the 2 runs are one family
(results/palette_w4096_weights.txt).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # reports/2026-12-01_timestral_backbone
RES = EXP / "results"
sys.path.insert(0, str(HERE))
import plot_loss_parts as LP  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

LINES = [  # (scores csv, run, legend name, hue, marker, line style)
    (RES / "scores.csv", "timestral_w4096_align", "L_align, horizons 1 to 32, window 4,096", "#040f93", "*", "-"),
    (RES / "timestral_w4096_align_cov_rep1c" / "scores.csv", "timestral_w4096_align_cov_rep1c",
     "L_align, horizons 1 to 32, window 4,096,\ncovariates, L_rep weight 1, constant positive",
     "#040f93", "8", "--"),
    (RES / "scores.csv", "timestral_w4096_tau03", "4 / 1 / 1 (reference)", "#5c0c58", "p", "-"),
    (RES / "timestral_w4096_tau03_sigrege01" / "scores.csv", "timestral_w4096_tau03_sigrege01",
     "4 / 0.1 / 1", "#009999", ">", "-"),
    (RES / "timestral_w4096_tau03_cw1" / "scores.csv", "timestral_w4096_tau03_cw1",
     "1 / 0.025 / 0.25", "#c85f00", "<", "-"),
    (RES / "timestral_w4096_tau25_cw1" / "scores.csv", "timestral_w4096_tau25_cw1",
     "1 / 0.025 / 0.25, tau 2.5", "#0000ee", "v", "--"),
    (RES / "timestral_w4096_tau03_cw1_dk07" / "scores.csv", "timestral_w4096_tau03_cw1_dk07",
     "1 / 0.025 / 0.25, DropKey 0.7", "#a82848", "d", "-"),
    (RES / "timestral_w4096_tau25_cw20" / "scores.csv", "timestral_w4096_tau25_cw20",
     "20 / 0.025 / 0.25, tau 2.5", "#8800b8", "H", "--"),
    (RES / "timestral_w4096_tau25_cw20_ema_const" / "scores.csv", "timestral_w4096_tau25_cw20_ema_const",
     "20 / 0.025 / 0.25, tau 2.5, constant teacher momentum", "#ff2277", "s", "--"),
    (RES / "timestral_w4096_tau25_cw20_ema0" / "scores.csv", "timestral_w4096_tau25_cw20_ema0",
     "20 / 0.025 / 0.25, tau 2.5, no teacher", "#445500", "X", "--"),
    (RES / "timestral_w4096_tau25_cw100" / "scores.csv", "timestral_w4096_tau25_cw100",
     "100 / 0.025 / 0.25, tau 2.5", "#225588", "P", "--"),
    (RES / "timestral_w4096_tau25_cw20_matched" / "scores.csv", "timestral_w4096_tau25_cw20_matched",
     "20 / 0.025 / 0.25, tau 2.5, matched negatives", "#cc33cc", "o", "-."),
    (RES / "timestral_w4096_tau25_cw20_matched_norep" / "scores.csv", "timestral_w4096_tau25_cw20_matched_norep",
     "20 / 0.025 / 0.25, tau 2.5, matched negatives,\nno representation pair", "#cc33cc", "^", ":"),
    (RES / "timestral_w4096_tau25_cw20_matched_norep_dk025" / "scores.csv",
     "timestral_w4096_tau25_cw20_matched_norep_dk025",
     "20 / 0.025 / 0.25, tau 2.5, matched negatives,\nno representation pair, DropKey 0.25", "#cc33cc", "D", "--"),
]
PARTS = [  # (results folder, file stem, weights, tau, panel title, the switch line of the reference)
    ("run6", "timestral_w4096_tau03", (4, 1, 1), 0.3, "4 / 1 / 1 (reference)", True),
    ("timestral_w4096_tau03_sigrege01", "timestral_w4096_tau03_sigrege01", (4, 0.1, 1), 0.3, "4 / 0.1 / 1", False),
    ("timestral_w4096_tau03_cw1", "timestral_w4096_tau03_cw1", (1, 0.025, 0.25), 0.3,
     "1 / 0.025 / 0.25 (y axis: 1/4)", False),
    ("timestral_w4096_tau25_cw1", "timestral_w4096_tau25_cw1", (1, 0.025, 0.25), 2.5,
     "1 / 0.025 / 0.25, tau 2.5 (y axis: 1/4)", False),
    ("timestral_w4096_tau03_cw1_dk07", "timestral_w4096_tau03_cw1_dk07", (1, 0.025, 0.25), 0.3,
     "1 / 0.025 / 0.25, DropKey 0.7 (y axis: 1/4)", False),
    ("timestral_w4096_tau25_cw20", "timestral_w4096_tau25_cw20", (20, 0.025, 0.25), 2.5,
     "20 / 0.025 / 0.25, tau 2.5 (y axis: × 5)", False),
]
METRICS = [("mase", "GM-MASE"), ("crps", "GM-CRPS")]
NOISE = {"mase": 0.0186, "crps": 0.0105}  # the training-noise thresholds of the score table
REFERENCE = "4 / 1 / 1 (reference)"
NO_TEACHER = "20 / 0.025 / 0.25, tau 2.5, no teacher"
# At 10k, this run (GM-MASE 0.8255) and the constant teacher momentum run (0.8256) overlap:
# a higher zorder keeps its octagon visible.
COVARIATES = "L_align, horizons 1 to 32, window 4,096,\ncovariates, L_rep weight 1, constant positive"
BAND = "4 / 1 / 1 ± noise threshold"
BEST_BAND = "Our best training ± noise threshold"
MARKER = 5  # typographic points: the marker size of the run lines
EDGE = 0.08  # the x margin of a panel, as a share of the step range: room for the spread markers


def times(w, name):
    return name if w == 1 else f"{w:g} × {name}"


def loss_parts(folder, stem, weights, tau):
    """(binned weighted parts, stack keys, last step) of one run, checked against its logged loss."""
    c, w_e, w_h = weights
    d = LP.read_run(RES / folder, stem)
    p = pd.DataFrame({"step": d.step, "joint": c * d.l_joint, "sigreg_e": w_e * d.sigreg_e,
                      "sigreg_h": w_h * d.sigreg_h, "loss": d.loss})
    joint = f"contrastive loss, tau {tau:g}"
    keys = [("joint", times(c, joint) if c != 1 else joint[0].upper() + joint[1:], "#f9d60c"),
            ("sigreg_e", times(w_e, "SIGReg on e"), "#00a0c8"), ("sigreg_h", times(w_h, "SIGReg on h"), "#7ce0a3")]
    rel = ((p[["joint", "sigreg_e", "sigreg_h"]].sum(axis=1) - p.loss).abs() / p.loss.abs()).max()
    assert rel < 1e-4, (stem, rel)
    last = int(p.step.max())
    edges = np.unique(np.round(np.geomspace(1, last + 1, 90)).astype(int))
    p["bin"] = np.searchsorted(edges, p.step, side="right") - 1
    g = p.groupby("bin")
    out = g[["joint", "sigreg_e", "sigreg_h", "loss"]].mean()
    out["mid"] = np.sqrt(g.step.min() * g.step.max())
    print(f"{stem}: to step {last}, largest |sum - loss| / loss {rel:.1e}")
    return out, keys, last


def loss_figure():
    parts = [loss_parts(folder, stem, w, tau) for folder, stem, w, tau, _, _ in PARTS]
    switch = LP.switch_step(RES / PARTS[0][0], PARTS[0][1])
    fig, axes = plt.subplots(2, 3, figsize=(18.6, 9.6))
    fig.suptitle("Weighted parts of the training loss, by weights (contrastive / SIGReg e / SIGReg h)",
                 x=0.01, ha="left", color=LP.INK, fontsize=12.5)
    top = max(p[0][["joint", "sigreg_e", "sigreg_h"]].sum(axis=1).max() for p in parts[:2]) * 1.05
    xmax = parts[0][2]
    for ax, (binned, keys, last), (_, _, w, _, title, has_switch) in zip(axes.flat, parts, PARTS):
        LP.panel(ax, binned, keys, f"{title}, to step {last / 1000:.1f}k", xmax, switch if has_switch else None)
        ax.set_ylim(0, top * w[0] / 4)
    for row in axes:
        row[0].set_ylabel("Weighted part of the loss", color=LP.INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(EXP / "plots" / "loss_parts_w4096_weights.png", dpi=150)


def score_runs():
    """[(B4 scores, legend name, hue, marker, line style)] of the runs with scores."""
    runs = []
    for path, run, name, hue, marker, style in LINES:
        s = pd.read_csv(path, dtype={"score_sha": str})
        s = s[(s.run == run) & (s.decode == "b4")].sort_values("stop_k")
        if s.empty:
            print(f"{run}: no scores yet, no line")
            continue
        runs.append((s, name, hue, marker, style))
    return runs


def column(term, metric):
    return f"gm_{metric}" if term == "all" else f"{term}_gm_{metric}"


def panel_limits(runs, levels, term, metric):
    """The y limits of a panel: every line and band except the no-teacher run, with a margin of 6 %."""
    noise = NOISE[metric] if term == "all" else 0  # the noise thresholds are for all 97 configurations
    best = levels[("best", term, metric)]
    shown = [levels[(key, term, metric)] for key, _, _ in SC.LEVELS] + [best - noise, best + noise]
    for s, name, _, _, _ in runs:
        if name != NO_TEACHER:
            band = noise if name == REFERENCE else 0
            shown += [(s[column(term, metric)] - band).min(), (s[column(term, metric)] + band).max()]
    pad = (max(shown) - min(shown)) * 0.06
    return min(shown) - pad, max(shown) + pad


def swarm(ys, gap):
    """The x offsets (pixels) of markers at the heights ys (pixels), in this order: each marker takes the first
    offset of 0, +gap / 2, -gap / 2, +gap, -gap, ... at which its center is at least gap from each center before it."""
    placed = []
    for y in ys:
        steps = (n * sign * gap / 2 for n in range(64) for sign in ((1,) if n == 0 else (1, -1)))
        dx = next(d for d in steps if all(np.hypot(d - px, y - py) >= gap for px, py in placed))
        placed.append((dx, y))
    return [dx for dx, _ in placed]


def spread_markers(ax):
    """At each stop, move the markers of the run lines apart where they touch (swarm, in the order of LINES), with
    a gap of MARKER + 1 points between 2 centers. Call it after the layout: the offsets are pixels of the final
    panel. The levels (no marker) and the no-teacher markers (no line) stay."""
    lines = [ln for ln in ax.get_lines() if ln.get_marker() not in ("None", "") and ln.get_linestyle() != "None"]
    xs = [np.array(ln.get_xdata(), dtype=float) for ln in lines]
    per_px = 1 / (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    gap = (MARKER + 1) * ax.figure.dpi / 72
    for k in sorted({k for x in xs for k in x}):
        hits = [(i, j) for i, x in enumerate(xs) for j in np.flatnonzero(x == k)]
        ys = [ax.transData.transform((k, lines[i].get_ydata()[j]))[1] for i, j in hits]
        for (i, j), dx in zip(hits, swarm(ys, gap)):
            xs[i][j] = k + dx * per_px
    for ln, x in zip(lines, xs):
        ln.set_xdata(x)
    inside = ax.get_window_extent()
    for ln in lines:
        px = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))[:, 0]
        assert (px - gap / 2 >= inside.x0).all() and (px + gap / 2 <= inside.x1).all(), ln.get_label()


def scores_panel(ax, runs, levels, term, metric):
    """The 2 Timestral levels and each run. The noise bands: in the panels of all 97 configurations only."""
    SC.style(ax)
    for key, name, hue in SC.LEVELS:
        level = levels[(key, term, metric)]
        ax.axhline(level, color=hue, linewidth=1.2, linestyle=(0, (5, 3)), label=name, zorder=1)
        if key == "best" and term == "all":  # the summary compares the runs with this line
            ax.axhspan(level - NOISE[metric], level + NOISE[metric], color=hue, alpha=0.10, linewidth=0,
                       label=BEST_BAND, zorder=0)
    low, top = panel_limits(runs, levels, term, metric)
    ax.set_ylim(low, top)
    for s, name, hue, marker, style in runs:
        y = s[column(term, metric)]
        if name == NO_TEACHER:  # above the scale: its marker on the top edge, its value as a label
            assert (y > top).all(), (term, metric)
            ax.plot(s.stop_k, [top] * len(s), color=hue, marker=marker, markersize=6,
                    linestyle="none", clip_on=False, label=name, zorder=4)
            for k, v in zip(s.stop_k, y):
                ax.annotate(f"{v:.2f}", (k, top), xytext=(6, -13), textcoords="offset points",
                            color=hue, fontsize=8, annotation_clip=False)
            continue
        if name == REFERENCE and term == "all":
            ax.fill_between(s.stop_k, y - NOISE[metric], y + NOISE[metric],
                            color=hue, alpha=0.13, linewidth=0, label=BAND, zorder=2)
        ax.plot(s.stop_k, y, color=hue, marker=marker, markersize=MARKER, linewidth=1.6,
                linestyle=style, label=name, zorder=3.5 if name == COVARIATES else 3)


def scores_figure():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    runs = score_runs()
    stops = sorted({int(k) for s, _, _, _, _ in runs for k in s.stop_k})
    edge = (stops[-1] - stops[0]) * EDGE
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 8.8))
    fig.suptitle("Scores at window 4,096 with the full context, by weights (contrastive / SIGReg e / SIGReg h)",
                 x=0.01, ha="left", color=SC.INK, fontsize=12.5)
    for r, (metric, label) in enumerate(METRICS):
        for c, (term, term_label) in enumerate(SC.TERMS):
            ax = axes[r, c]
            scores_panel(ax, runs, levels, term, metric)
            ax.set_xticks(stops, [f"{k}k" for k in stops], fontsize=7.5)
            ax.set_xlim(stops[0] - edge, stops[-1] + edge)  # the spread markers stay inside the panel
            ax.set_title(f"{label}, {term_label}", color=SC.INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("Training step", color=SC.INK2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    names = []
    for _, n, _, _, _ in runs:
        names.append(n)
        if n == REFERENCE:
            names.append(BAND)
    for key, n, _ in SC.LEVELS:
        names += [n, BEST_BAND] if key == "best" else [n]
    order = [labels.index(n) for n in names]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.775, 0.93), frameon=False, fontsize=9, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 0.77, 0.96))
    for ax in axes.flat:
        spread_markers(ax)
    fig.savefig(EXP / "plots" / "scores_w4096.png", dpi=150)


if __name__ == "__main__":
    loss_figure()
    scores_figure()
