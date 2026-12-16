"""GM-MASE and GM-CRPS of our D2Z runs of 80k steps at each scored stop, against the Timestral D2Z runs.

    python3 plot_scores_stage2_w8192.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_stage2_w8192.png: 2 panels (GM-MASE, GM-CRPS), all 97 configurations at the
context of 8,192 values. Lines: the 2 second stages, the width-192 run from scratch and the 2 width-192
runs with the EMA ramp (window 8,192, decode b4, results/<run>/scores.csv), Timestral arm 3
synthetic8h_moirai_cov_32k (window 32,768, step 0 to 80k, results/timestral_synthetic8h_moirai_cov_32k_terms.csv)
and the 2 Timestral runs from scratch: moirai_cov8h_d2z (window 8,192) and moirai_cov8h_d2z_32k (window
32,768), both from results/timestral_moirai_cov8h_d2z*_terms.csv. Each label of our runs starts with the
teacher momentum of the run: "EMA fixed at 0.99995" (--ema-schedule constant) or "EMA ramp 0.99995 to 1"
(--ema-schedule ramp). The Timestral runs train in value space, with no teacher. A separate point at
x = 82: the 80k save of the second stage with no L_rep, scored with a D2Z 15k head trained on this save
(the head recipe of the width-192 run, results/timestral_w8192_align_cov_rep0_d2z80k/head_test_80k/results/).
Green X marks: phase 2 of the width-192 run at its own steps 10,000 and 80,000 (window 32,768, batch 64,
from the 80k save of the width-192 run, head D2Z 15k on 256 rows of 32,768 values), scored at the context
of 8,192 values (results/timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k/scores.csv).
Flat levels: the released Timestral-5M and our best Timestral-5M training
(results/timestral_refs.csv). In each panel, a shaded band extends one noise threshold above and
below the moirai_cov8h_d2z line. Open circles in the GM-CRPS panel: at 5 points of our runs, the GM-CRPS
without the configuration that the stop file names (the largest CRPS ratio, or car_parts/M/short), with a
thin vertical line to the filled point (results/<run>/stop_<k>k.md). The legend gives the start of the weights, the rate schedule,
the window, the batch, the rows and the head of each run. Left legend: the Timestral runs and our
runs with the EMA ramp. Right legend: our runs with the EMA fixed.
Full colour: the 3 width-192 runs, moirai_cov8h_d2z, its band and the open circles (the lines of the
verdict). Opacity 0.35: arm 3, moirai_cov8h_d2z_32k, the 2 second stages, the open square and phase 2.
"""
import re
from collections import namedtuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
OUT = EXP / "plots" / "scores_stage2_w8192.png"
D2Z = "rate: 10k warmup to 1e-3, then linear to 0 at 80k (D2Z)"
STAGE2_ROWS = "rows 206 real (covariates) / 8 ARMA / 19 composite / 23 crossfade (arm 3 shares)"
D192H8_ROWS = "rows 212 real (covariates) / 8 ARMA / 16 composite / 20 crossfade (moirai_cov8h_d2z shares)"
DEFAULT_HEAD = "head: the default head (30,000 steps, cosine)"
D192H8_HEAD = "head: D2Z 15k (15,000 steps, linear to 0)"
EMA_FIXED = "EMA fixed at 0.99995"     # --ema-schedule constant
EMA_RAMP = "EMA ramp 0.99995 to 1"    # --ema-schedule ramp (the default)
NO_POSITIVE = "L_rep 1, positive pair removed"  # --rep-weight 1 --rep-positive constant
OURS = [  # (run, legend name, hue, marker, line width)
    ("timestral_w8192_align_rep1c_cov_d2z80k",
     f"{EMA_FIXED} · second stage: L_align, {NO_POSITIVE} · window 8,192 · batch 256\n{STAGE2_ROWS}\n"
     f"from the 80k save of our synthetic L_align run · {D2Z}\n{DEFAULT_HEAD}", "#c2187a", "o", 1.6),
    ("timestral_w8192_align_cov_rep0_d2z80k",
     f"{EMA_FIXED} · second stage: L_align, no L_rep · window 8,192 · batch 256\n{STAGE2_ROWS}\n"
     f"from the 80k save of our synthetic L_align run · {D2Z}\n{DEFAULT_HEAD}", "#e8890c", "s", 1.6),
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k",
     f"{EMA_FIXED} · the width-192 run: width 192, 8 heads of 24 · L_align, no L_rep · window 8,192 · batch 256\n"
     f"{D192H8_ROWS}\nfrom scratch · {D2Z}\n{D192H8_HEAD}", "#d62728", "P", 1.6),
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
     f"{EMA_RAMP} · width 192, 8 heads of 24 · L_align, no L_rep · window 8,192 · batch 256\n"
     f"{D192H8_ROWS}\nfrom scratch · {D2Z}\n{D192H8_HEAD}", "#1b2a8a", "P", 2.2),
    ("timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
     f"{EMA_RAMP} · width 192, 8 heads of 24 · L_align, {NO_POSITIVE} · window 8,192 · batch 256\n"
     f"{D192H8_ROWS}\nfrom scratch · {D2Z}\n{D192H8_HEAD}", "#8a7a00", "h", 2.2),
]
TIMESTRAL = [  # (terms CSV stem, legend name, hue, marker): value space, the head trains with the backbone
    ("timestral_synthetic8h_moirai_cov_32k_terms",
     "Timestral arm 3 synthetic8h_moirai_cov_32k (value space) · window 32,768 · batch 66\n"
     f"from synthetic8h_const at 80k (step 0 of the x axis) · {D2Z}", "#6a3d9a", "v"),
    ("timestral_moirai_cov8h_d2z_32k_terms",
     "Timestral moirai_cov8h_d2z_32k (value space) · window 32,768 · batch 64\n"
     f"from scratch · {D2Z}", "#0f8b8d", "^"),
    ("timestral_moirai_cov8h_d2z_terms",
     f"Timestral moirai_cov8h_d2z (value space) · width 192, 8 heads of 24 · window 8,192 · batch 256\n{D192H8_ROWS}\n"
     f"from scratch · {D2Z}", "#8c564b", "D"),
]
BASE = "timestral_moirai_cov8h_d2z_terms"
BASE_BAND = "moirai_cov8h_d2z ± noise threshold: the largest score gap of 2 seeds of our width-320 backbone"
ORANGE = "timestral_w8192_align_cov_rep0_d2z80k"
TEST = (EXP / "results" / ORANGE / "head_test_80k" / "results" /
        f"score_{ORANGE}_80k_d2z15k_b4_384eda78.txt")
TEST_NAME = f"{EMA_FIXED} · the 80k save of the second stage with no L_rep, D2Z 15k head"
P2 = "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"
P2_NAME = (f"{EMA_FIXED} · phase 2 of the width-192 run at its steps 10,000 and 80,000 · window 32,768 · batch 64\n"
           f"from the 80k save of the width-192 run · {D2Z}\n"
           "head: D2Z 15k on 256 rows of 32,768 values")
P2_HUE = "#008a17"
# The series that are context for the verdict: opacity PALE_ALPHA. The 3 width-192 runs, moirai_cov8h_d2z, its band
# and the open circles keep full colour.
PALE_ALPHA = 0.35
PALE = {"timestral_synthetic8h_moirai_cov_32k_terms", "timestral_moirai_cov8h_d2z_32k_terms",
        "timestral_w8192_align_rep1c_cov_d2z80k", "timestral_w8192_align_cov_rep0_d2z80k"}
# The 5 GM-CRPS points with one configuration that puts a difference of the table emaramp_w8192 beyond the noise
# threshold. Each stop file gives the GM-CRPS over the other 96 configurations: the line "Over the other 96" (the
# configuration with the largest CRPS ratio) or the car_parts/M/short line. side: the run that the value is for
# ("ramp": the EMA-ramp run of the file, "fixed": the width-192 run).
Outlier = namedtuple("Outlier", "run stop_k folder line side")
RAMP0 = "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k"
RAMP1 = "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"
FIXED = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
OUTLIERS = [Outlier(RAMP0, 10, RAMP0, "other", "ramp"), Outlier(RAMP0, 20, RAMP0, "other", "ramp"),
            Outlier(RAMP1, 10, RAMP1, "other", "ramp"), Outlier(RAMP1, 60, RAMP1, "other", "ramp"),
            Outlier(FIXED, 40, RAMP0, "car_parts", "fixed")]
LINE = {"other": r"Over the other 96 configurations at the context 8,192 \(GM-MASE / GM-CRPS\): ",
        "car_parts": r"car_parts/M/short at the context 8,192: [^\n]*?Without it, over 96 configurations: "}
PAIR = r"EMA ramp ([0-9.]+) / ([0-9.]+), EMA fixed ([0-9.]+) / ([0-9.]+)"


def our_scores(run):
    s = pd.read_csv(EXP / "results" / run / "scores.csv", dtype={"score_sha": str})
    return s[s.decode == "b4"].sort_values("stop_k")


def timestral_scores(stem):
    s = pd.read_csv(EXP / "results" / f"{stem}.csv")
    return s[s.term == "all"].sort_values("stop_k")


def head_test(ax, metric, default):
    """The 80k save of the no-L_rep second stage with the D2Z 15k head, beside its default head."""
    text = TEST.read_text()
    test = {m: float(re.search(rf"^GM-{m.upper()} \(97 configs\): ([0-9.]+)", text, re.M).group(1))
            for m in ("mase", "crps")}
    at80 = default.set_index("stop_k")
    name = TEST_NAME  # the difference to the default head: protocol.head_recipes of details.json
    x = 82
    ax.plot([80, x], [at80[f"gm_{metric}"][80], test[metric]], color="#e8890c", linewidth=0.9,
            linestyle=":", alpha=PALE_ALPHA, zorder=3)
    ax.plot([x], [test[metric]], color="#e8890c", marker="s", markersize=6.5,
            markerfacecolor="white", linestyle="none", alpha=PALE_ALPHA, label=name, zorder=3.6)


def phase2(ax, metric):
    """Phase 2 of the width-192 run at its own steps 10,000 and 80,000, at the context of 8,192 values."""
    s = pd.read_csv(EXP / "results" / P2 / "scores.csv", dtype={"score_sha": str})
    s = s[s.decode == "b4_c8192"].sort_values("stop_k")
    ax.plot(s.stop_k, s[f"gm_{metric}"], color=P2_HUE, marker="X", markersize=8, linewidth=1.0,
            linestyle=":", alpha=PALE_ALPHA, label=P2_NAME, zorder=3.7)


def outliers(ax):
    """GM-CRPS panel: an open circle at the GM-CRPS without the one configuration of the stop file.
    Returns the names of the configurations."""
    hues = {run: hue for run, _, hue, _, _ in OURS}
    names = []
    for o in OUTLIERS:
        text = (EXP / "results" / o.folder / f"stop_{o.stop_k}k.md").read_text()
        values = re.search(LINE[o.line] + PAIR, text).groups()
        crps = float(values[1] if o.side == "ramp" else values[3])
        if o.line == "other":
            names.append(re.search(r"largest CRPS ratio[^\n]*\n\n[^\n]*\n[^\n]*\n\| ([^|]+?) \|", text).group(1))
        else:
            names.append("car_parts/M/short")
        filled = our_scores(o.run).set_index("stop_k").gm_crps[o.stop_k]
        ax.plot([o.stop_k, o.stop_k], [filled, crps], color=hues[o.run], linewidth=0.8, zorder=3.9)
        ax.plot([o.stop_k], [crps], color=hues[o.run], marker="o", markersize=6.5, markerfacecolor="white",
                markeredgewidth=1.4, linestyle="none", zorder=4)
        print(f"{o.run} {o.stop_k}k: {filled:.4f} to {crps:.4f} without {names[-1]}")
    return list(dict.fromkeys(names))


def panel(ax, levels, metric, timestral):
    SC.style(ax)
    for key, name, hue in SC.LEVELS:
        level = levels[(key, "all", metric)]
        ax.axhline(level, color=hue, linewidth=1.2, linestyle=(0, (5, 3)), label=name, zorder=1)
    col = f"gm_{metric}"
    for (stem, name, hue, marker), curve in zip(TIMESTRAL, timestral):
        ax.plot(curve.stop_k, curve[col], color=hue, marker=marker, markersize=6, linewidth=1.4,
                linestyle=(0, (4, 2)), alpha=PALE_ALPHA if stem in PALE else 1, label=name, zorder=3)
        if stem == BASE:  # the noise band of the verdict, around the moirai_cov8h_d2z line
            ax.fill_between(curve.stop_k, curve[col] - SC.NOISE[metric],
                            curve[col] + SC.NOISE[metric], color=hue, alpha=0.13, linewidth=0,
                            label=BASE_BAND, zorder=0)
    for run, name, hue, marker, width in OURS:
        s = our_scores(run)
        ax.plot(s.stop_k, s[col], color=hue, marker=marker, markersize=5 if width < 2 else 6.5,
                linewidth=width, alpha=PALE_ALPHA if run in PALE else 1, label=name,
                zorder=3.5 if width < 2 else 3.8)
    head_test(ax, metric, our_scores(ORANGE))
    phase2(ax, metric)
    names = outliers(ax) if metric == "crps" else None
    ax.set_xticks(range(0, 81, 10),
                  ["0"] + [f"{k}k" for k in range(10, 81, 10)], fontsize=7.5)
    ax.set_xlim(-3, 86)
    ax.set_xlabel("Step of the D2Z run", color=SC.INK2, fontsize=9)
    return names


def main():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    timestral = [timestral_scores(stem) for stem, *_ in TIMESTRAL]
    fig, grid = plt.subplots(2, 2, figsize=(17, 10.6), gridspec_kw={"height_ratios": [1, 0.86]})
    axes, legend_axes = grid[0], grid[1]
    fig.suptitle("Scores at the context of 8,192 values, all 97 configurations", x=0.01, ha="left",
                 color=SC.INK, fontsize=12)
    names = None
    for c, (metric, label) in enumerate(SC.METRICS):
        names = panel(axes[c], levels, metric, timestral) or names
        axes[c].set_title(f"{label}, lower is better", color=SC.INK, fontsize=10.5, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    for c in range(2):
        legend_axes[c].axis("off")
    # Left: the 2 levels, the 3 Timestral runs, the noise band and our 2 runs with the EMA ramp.
    # Right: our runs with the EMA fixed, the head test and phase 2.
    left = [i for i, name in enumerate(labels) if not name.startswith(EMA_FIXED)]
    right = [i for i, name in enumerate(labels) if name.startswith(EMA_FIXED)]
    open_handle = plt.Line2D([0], [0], color=SC.INK2, marker="o", markersize=6.5, markerfacecolor="white",
                             markeredgewidth=1.4, linestyle="none")
    open_name = ("open circle (GM-CRPS): the point without one configuration\n("
                 + ", ".join(names[:-1]) + " or " + names[-1] + ")")
    for ax, part, extra in ((legend_axes[0], left, []), (legend_axes[1], right, [(open_handle, open_name)])):
        ax.legend([handles[i] for i in part] + [h for h, _ in extra], [labels[i] for i in part] + [n for _, n in extra],
                  loc="upper left", frameon=False, fontsize=8.3, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
