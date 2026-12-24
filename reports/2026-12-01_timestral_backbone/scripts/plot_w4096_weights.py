"""Generate 2 figures for the contrastive loss runs with a lower weight on SIGReg on e.

    python3 plot_w4096_weights.py   # from reports/2026-12-01_timestral_backbone/scripts/

Each run is named by its weights: contrastive loss / SIGReg on e / SIGReg on h.

1. plots/scores_w4096.png: full-context GM-MASE (top row) and GM-CRPS (bottom row) for the
   window 4,096 runs (decode b4): all 97 configurations, then the short (55), medium (21) and
   long (21) term configurations, with both Timestral-5M reference scores of each term from
   results/timestral_refs.csv. The scores come from results/scores.csv, and from
   results/<run>/scores.csv for the other runs. The figure omits runs without scores.
   In the panels of all 97 configurations, a band of +/- the noise threshold (0.0186 GM-MASE,
   0.0105 GM-CRPS) surrounds the line of the 4 / 1 / 1 run, and another band surrounds the line of
   the Timestral-5M training on the composite mix with cooldown, 166k steps. The noise thresholds are for the scores of all 97
   configurations, so the term panels have no band. The y limits of each panel come from
   the other lines and bands: the no-teacher run (scores above the scale) appears as its
   marker on the top edge, with its value as a label, and keeps its legend row. Below the legend, 2 lines
   define "matched negatives" and "no representation pair".
2. plots/loss_parts_w4096_weights.png: the weighted parts of the training loss for the
   6 contrastive loss runs, in 2 rows of 3 panels, averaged in bins on a logarithmic
   step scale. The y-axis range of a panel scales with the weight of its contrastive
   loss, divided by 4 (the contrastive loss weight of the 4 / 1 / 1 run): 1/4 for the weight 1, x 5 for the
   weight 20. The tick labels of each panel give its scale. The figure has no line at the code switch of
   the 4 / 1 / 1 run: the switch is an operational event.

Each run has its own hue and its own marker. Each run has a solid line, except the no-teacher
run, which has only its markers on the top edge. Between any 2 hues of the 15 runs and
the 2 Timestral-5M reference scores, the OKLab color difference (Delta E x 100) is at least 14.2 for normal
vision and 5.9 for color vision deficiency (CVD, the smaller of protan and deutan)
(results/palette_w4096_weights.txt, from scripts/palette_w4096.py). When the difference of a pair
is below 15 (normal) or 6 (CVD), the 2 runs of the pair have different markers. The
20 / 0.025 / 0.25, tau 2.5 run with the default negatives, no representation pair and DropKey
0.25 has no line until its first scores exist.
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

LINES = [  # (scores csv, run, legend name, hue, marker): one hue for each run, all lines solid
    (RES / "scores.csv", "timestral_w4096_align", "L_align, horizons 1 to 32, window 4,096", "#880033", "*"),
    (RES / "timestral_w4096_align_cov_rep1c" / "scores.csv", "timestral_w4096_align_cov_rep1c",
     "L_align, horizons 1 to 32, window 4,096,\ncovariates, L_rep 1, positive pair removed", "#005588", "8"),
    (RES / "scores.csv", "timestral_w4096_tau03", "Contrastive loss 4 / 1 / 1, tau 0.3", "#007744", "p"),
    (RES / "timestral_w4096_tau03_sigrege01" / "scores.csv", "timestral_w4096_tau03_sigrege01",
     "4 / 0.1 / 1", "#dd0044", ">"),
    (RES / "timestral_w4096_tau03_cw1" / "scores.csv", "timestral_w4096_tau03_cw1",
     "1 / 0.025 / 0.25", "#5511aa", "<"),
    (RES / "timestral_w4096_tau25_cw1" / "scores.csv", "timestral_w4096_tau25_cw1",
     "1 / 0.025 / 0.25, tau 2.5", "#ee6600", "v"),
    (RES / "timestral_w4096_tau03_cw1_dk07" / "scores.csv", "timestral_w4096_tau03_cw1_dk07",
     "1 / 0.025 / 0.25, DropKey 0.7", "#aa00bb", "d"),
    (RES / "timestral_w4096_tau25_cw20" / "scores.csv", "timestral_w4096_tau25_cw20",
     "20 / 0.025 / 0.25, tau 2.5", "#7711ff", "H"),
    (RES / "timestral_w4096_tau25_cw20_ema_const" / "scores.csv", "timestral_w4096_tau25_cw20_ema_const",
     "20 / 0.025 / 0.25, tau 2.5, EMA fixed at 0.99995", "#ee55aa", "s"),
    (RES / "timestral_w4096_tau25_cw20_ema0" / "scores.csv", "timestral_w4096_tau25_cw20_ema0",
     "20 / 0.025 / 0.25, tau 2.5, no teacher", "#995588", "X"),
    (RES / "timestral_w4096_tau25_cw100" / "scores.csv", "timestral_w4096_tau25_cw100",
     "100 / 0.025 / 0.25, tau 2.5", "#119999", "P"),
    (RES / "timestral_w4096_tau25_cw20_matched" / "scores.csv", "timestral_w4096_tau25_cw20_matched",
     "20 / 0.025 / 0.25, tau 2.5, matched negatives", "#995500", "o"),
    (RES / "timestral_w4096_tau25_cw20_matched_norep" / "scores.csv", "timestral_w4096_tau25_cw20_matched_norep",
     "20 / 0.025 / 0.25, tau 2.5, matched negatives,\nno representation pair", "#00aa33", "^"),
    (RES / "timestral_w4096_tau25_cw20_matched_norep_dk025" / "scores.csv",
     "timestral_w4096_tau25_cw20_matched_norep_dk025",
     "20 / 0.025 / 0.25, tau 2.5, matched negatives,\nno representation pair, DropKey 0.25", "#0000dd", "D"),
    (RES / "timestral_w4096_tau25_cw20_norep_dk025" / "scores.csv", "timestral_w4096_tau25_cw20_norep_dk025",
     "20 / 0.025 / 0.25, tau 2.5,\nno representation pair, DropKey 0.25", "#ee11ff", "h"),
]
# The teacher momentum of each run, the last line of its legend name: the EMA ramp 0.99995 to 1 (--ema-schedule
# ramp, the default). The 2 runs with another teacher have no such line: their names give their teacher,
# EMA fixed at 0.99995 (--ema-schedule constant, the planned ablation) and no teacher (--ema-tau 0).
RAMP = "\nEMA ramp 0.99995 to 1"
OWN_TEACHER = ("timestral_w4096_tau25_cw20_ema_const", "timestral_w4096_tau25_cw20_ema0")
LINES = [(path, run, name if run in OWN_TEACHER else name + RAMP, hue, marker)
         for path, run, name, hue, marker in LINES]
PARTS = [  # (results folder, file stem, weights, tau, panel title)
    ("run6", "timestral_w4096_tau03", (4, 1, 1), 0.3, "Contrastive loss 4 / 1 / 1, tau 0.3"),
    ("timestral_w4096_tau03_sigrege01", "timestral_w4096_tau03_sigrege01", (4, 0.1, 1), 0.3, "4 / 0.1 / 1"),
    ("timestral_w4096_tau03_cw1", "timestral_w4096_tau03_cw1", (1, 0.025, 0.25), 0.3, "1 / 0.025 / 0.25"),
    ("timestral_w4096_tau25_cw1", "timestral_w4096_tau25_cw1", (1, 0.025, 0.25), 2.5, "1 / 0.025 / 0.25, tau 2.5"),
    ("timestral_w4096_tau03_cw1_dk07", "timestral_w4096_tau03_cw1_dk07", (1, 0.025, 0.25), 0.3,
     "1 / 0.025 / 0.25, DropKey 0.7"),
    ("timestral_w4096_tau25_cw20", "timestral_w4096_tau25_cw20", (20, 0.025, 0.25), 2.5, "20 / 0.025 / 0.25, tau 2.5"),
]
METRICS = [("mase", "GM-MASE"), ("crps", "GM-CRPS")]
NOISE = {"mase": 0.0186, "crps": 0.0105}  # the training-noise thresholds of the score table
REFERENCE = "Contrastive loss 4 / 1 / 1, tau 0.3" + RAMP
# The 2 terms of the legend names, below the legend of plots/scores_w4096.png. loss.py at 3ca9ebd8 (the code of the
# matched runs, results/<run>/run.env): lines 138 and 139 (matched: the h negatives with the forecast as anchor)
# and line 179 (log_rep is None with no representation pair).
TERMS = ("matched negatives: the forecast gets the negatives of the latent\n"
         "no representation pair: the numerator does not hold\nthe pair (h_t, teacher h_t)")
NO_TEACHER = "20 / 0.025 / 0.25, tau 2.5, no teacher"
# At 10k, this run (GM-MASE 0.8255) and the run with EMA fixed at 0.99995 (0.8256) overlap:
# a higher zorder keeps its octagon visible.
COVARIATES = "L_align, horizons 1 to 32, window 4,096,\ncovariates, L_rep 1, positive pair removed" + RAMP
BAND = "Contrastive loss 4 / 1 / 1, tau 0.3 ± noise threshold"
BEST_BAND = "Timestral-5M, composite mix with cooldown, 166k steps\n± noise threshold"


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
    parts = [loss_parts(folder, stem, w, tau) for folder, stem, w, tau, _ in PARTS]
    fig, axes = plt.subplots(2, 3, figsize=(18.6, 9.6))
    fig.suptitle("Weighted parts of the training loss by weights (contrastive / SIGReg e / SIGReg h), "
                 "EMA ramp 0.99995 to 1", x=0.01, ha="left", color=LP.INK, fontsize=12.5)
    top = max(p[0][["joint", "sigreg_e", "sigreg_h"]].sum(axis=1).max() for p in parts[:2]) * 1.05
    xmax = parts[0][2]
    for ax, (binned, keys, last), (_, _, w, _, title) in zip(axes.flat, parts, PARTS):
        LP.panel(ax, binned, keys, f"{title}, to step {last / 1000:.1f}k", xmax, None)  # no switch line
        ax.set_ylim(0, top * w[0] / 4)
    for row in axes:
        row[0].set_ylabel("Weighted part of the loss", color=LP.INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(EXP / "plots" / "loss_parts_w4096_weights.png", dpi=150)


def score_runs():
    """[(B4 scores, legend name, hue, marker)] of the runs with scores."""
    runs = []
    for path, run, name, hue, marker in LINES:
        if not path.exists():
            print(f"{run}: no scores yet, no line")
            continue
        s = pd.read_csv(path, dtype={"score_sha": str})
        s = s[(s.run == run) & (s.decode == "b4")].sort_values("stop_k")
        if s.empty:
            print(f"{run}: no scores yet, no line")
            continue
        runs.append((s, name, hue, marker))
    return runs


def column(term, metric):
    return f"gm_{metric}" if term == "all" else f"{term}_gm_{metric}"


def panel_limits(runs, levels, term, metric):
    """The y limits of a panel: every line and band except the no-teacher run, with a margin of 6 %."""
    noise = NOISE[metric] if term == "all" else 0  # the noise thresholds are for all 97 configurations
    best = levels[("best", term, metric)]
    shown = [levels[(key, term, metric)] for key, _, _ in SC.LEVELS] + [best - noise, best + noise]
    for s, name, _, _ in runs:
        if name != NO_TEACHER:
            band = noise if name == REFERENCE else 0
            shown += [(s[column(term, metric)] - band).min(), (s[column(term, metric)] + band).max()]
    pad = (max(shown) - min(shown)) * 0.06
    return min(shown) - pad, max(shown) + pad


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
    for s, name, hue, marker in runs:
        y = s[column(term, metric)]
        if name == NO_TEACHER:  # above the scale: its marker on the top edge, its value as a label
            assert (y > top).all(), (term, metric)
            ax.plot(s.stop_k, [top] * len(s), color=hue, marker=marker, markersize=6,
                    linestyle="none", clip_on=False, label=name, zorder=4)
            for k, v in zip(s.stop_k, y):
                ax.annotate(f"{v:.2f}", (k, top), xytext=(6, -9), textcoords="offset points",
                            color=hue, fontsize=8, annotation_clip=False)
            continue
        if name == REFERENCE and term == "all":
            ax.fill_between(s.stop_k, y - NOISE[metric], y + NOISE[metric],
                            color=hue, alpha=0.13, linewidth=0, label=BAND, zorder=2)
        ax.plot(s.stop_k, y, color=hue, marker=marker, markersize=5, linewidth=1.6,
                label=name, zorder=3.5 if name == COVARIATES else 3)


def scores_figure():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    runs = score_runs()
    stops = sorted({int(k) for s, _, _, _ in runs for k in s.stop_k})
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 8.8))
    fig.suptitle("Scores of our width-320 runs at window 4,096 with the full context, by weights (contrastive / SIGReg e / SIGReg h)",
                 x=0.01, ha="left", color=SC.INK, fontsize=12.5)
    for r, (metric, label) in enumerate(METRICS):
        for c, (term, term_label) in enumerate(SC.TERMS):
            ax = axes[r, c]
            scores_panel(ax, runs, levels, term, metric)
            ax.set_xticks(stops, [f"{k}k" for k in stops], fontsize=7.5)
            ax.set_title(f"{label}, {term_label}", color=SC.INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("Training step", color=SC.INK2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    names = []
    for _, n, _, _ in runs:
        names.append(n)
        if n == REFERENCE:
            names.append(BAND)
    for key, n, _ in SC.LEVELS:
        names += [n, BEST_BAND] if key == "best" else [n]
    order = [labels.index(n) for n in names]
    legend = fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
                        bbox_to_anchor=(0.775, 0.93), frameon=False, fontsize=9, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 0.77, 0.96))
    fig.canvas.draw()  # the 2 terms of the legend names, defined below the legend
    box = legend.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(box.x0 + 0.004, box.y0 - 0.012, TERMS, ha="left", va="top", fontsize=9, color=SC.INK)
    fig.savefig(EXP / "plots" / "scores_w4096.png", dpi=150)


if __name__ == "__main__":
    loss_figure()
    scores_figure()
