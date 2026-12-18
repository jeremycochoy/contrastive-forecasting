"""GM-MASE and GM-CRPS of our D2Z runs of 80k steps at each scored stop, against the Timestral D2Z runs.

    python3 plot_scores_stage2_w8192.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_stage2_w8192.png: 2 panels (GM-MASE, GM-CRPS), all 97 configurations at the
context of 8,192 values. Lines: the 2 second stages and the EMA-fixed width-192 run from scratch (window 8,192,
decode b4: B4 with our decode, results/<run>/scores.csv), the 2 width-192 runs with the EMA ramp (decode ts: B4 with
the Timestral decode, score.py of 8090b8a0, --decode timestral, the same heads. Dotted lines with hollow markers:
their decode b4, their official scores), Timestral arm 3
synthetic8h_moirai_cov_32k (window 32,768, step 0 to 80k, results/timestral_synthetic8h_moirai_cov_32k_terms.csv)
and the 2 Timestral runs from scratch: moirai_cov8h_d2z (window 8,192) and moirai_cov8h_d2z_32k (window
32,768), both from results/timestral_moirai_cov8h_d2z*_terms.csv. Each label of our runs starts with the code name and
the tag of the run, if any (legend_name of plot_scores_p32.py). Then it gives the teacher momentum of the run: "EMA
fixed at 0.99995" (--ema-schedule constant) or "EMA ramp 0.99995 to 1" (--ema-schedule ramp). The Timestral runs train
in value space, with no teacher. A separate point at x = 82: the 80k save of the second stage with no L_rep, scored with a D2Z 15k head trained on this save
(the head recipe of the EMA-fixed width-192 run, results/timestral_w8192_align_cov_rep0_d2z80k/head_test_80k/results/).
Green X marks: phase 2 of the EMA-fixed width-192 run at its own steps 10,000 and 80,000 (window 32,768, batch 64,
from the 80k save of the EMA-fixed width-192 run, head D2Z 15k on 256 rows of 32,768 values), scored at the context
of 8,192 values (results/timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k/scores.csv).
Flat levels: the released Timestral-5M and the Timestral-5M training on the composite mix with cooldown, 166k steps
(results/timestral_refs.csv). In each panel, a shaded band extends one noise threshold above and
below the moirai_cov8h_d2z line. Open circles in the GM-CRPS panel: at 5 points of our runs, the GM-CRPS
without the configuration that the stop file names (the largest CRPS ratio, or car_parts/M/short), with a
thin vertical line to its point with our decode (results/<run>/stop_<k>k.md).
The legends split the series by role. Left legend, block 1, in full colour: moirai_cov8h_d2z, its band,
the 3 width-192 runs with 6 + 6 layers at window 8,192, the dotted lines of our decode and the open circles. Its title gives once the settings
that these 4 runs share. The second line of each name gives the settings that they do not share (rows 1, 3, 4,
10 and 12 of results/timestral_differences_2026-12-16.md). Right legend: block 2, the 2 Timestral-5M levels.
Block 3, title "Pale: the other comparisons", opacity 0.35: arm 3, moirai_cov8h_d2z_32k, the 2 second stages,
the open square and phase 2, each with its start, rate, window, batch, rows and head. The commands of arm 3
and moirai_cov8h_d2z_32k: results/timestral_32k_commands.txt. Each name of our runs starts with its code name and its
tag, if any, then its teacher momentum.
"""
import re
from collections import namedtuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import plot_scores_p32 as P  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
OUT = EXP / "plots" / "scores_stage2_w8192.png"
D2Z = "rate: 10k warmup to 1e-3, then linear to 0 at 80k (D2Z)"
STAGE2_ROWS = "rows 206 real (covariates) / 8 ARMA / 19 composite / 23 crossfade (arm 3 shares)"
DEFAULT_HEAD = "head: the default head (30,000 steps, cosine)"
W320 = "width 320, 5 heads of 64, 6 + 6 layers"
# Block 1 of the left legend: its title gives once the settings that the 3 width-192 runs and moirai_cov8h_d2z
# share. The second line of each name: the settings that they do not share (results/timestral_differences_2026-12-16.md
# rows 1, 3, 4, 10 and 12). The convolution of our runs: --conv-kernel, default 3, in train.py of each code of these runs
# (fa01ce5e and 384eda78 line 119, 3c5e53e4 line 121), and no command sets it.
SHARED = ("Width 192 (the Timestral width), 8 heads of 24 · window 8,192 · batch 256 · from scratch\n"
          f"{D2Z} · rows 212 real (covariates) / 8 ARMA / 16 composite / 20 crossfade")
OUR_SIDE = "patch 16 · 6 + 6 layers · convolution of kernel 3 · head trained after the backbone (D2Z 15k) · B4 score, our decode"
TS_SIDE = "patch 16 · 6 + 6 layers · convolution of kernel 3 · head trained after the backbone (D2Z 15k) · B4 score, Timestral decode"
PALE_TITLE = "Pale: the other comparisons"
EMA_FIXED = "EMA fixed at 0.99995"     # --ema-schedule constant
EMA_RAMP = "EMA ramp 0.99995 to 1"    # --ema-schedule ramp (the default)
NO_POSITIVE = "L_rep 1, positive pair removed"  # --rep-weight 1 --rep-positive constant
OURS = [  # (run, legend name, hue, marker, line width)
    ("timestral_w8192_align_rep1c_cov_d2z80k",
     f"{EMA_FIXED} · second stage: L_align, {NO_POSITIVE}\n{W320} · window 8,192 · batch 256\n{STAGE2_ROWS}\n"
     f"from the 80k save of our synthetic L_align run · {D2Z}\n{DEFAULT_HEAD}", "#c2187a", "o", 1.6),
    ("timestral_w8192_align_cov_rep0_d2z80k",
     f"{EMA_FIXED} · second stage: L_align, no L_rep\n{W320} · window 8,192 · batch 256\n{STAGE2_ROWS}\n"
     f"from the 80k save of our synthetic L_align run · {D2Z}\n{DEFAULT_HEAD}", "#e8890c", "s", 1.6),
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k",
     f"{EMA_FIXED} · L_align, no L_rep\n{OUR_SIDE}", "#770000", "P", 1.6),
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
     f"{EMA_RAMP} · L_align, no L_rep\n{TS_SIDE}", "#1b2a8a", "P", 2.2),
    ("timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
     f"{EMA_RAMP} · L_align, {NO_POSITIVE}\n{TS_SIDE}", "#8a7a00", "h", 2.2),
]
TIMESTRAL = [  # (terms CSV stem, legend name, hue, marker): value space, the head trains with the backbone.
    # The window, batch, start and rate of the 2 runs at window 32,768: results/timestral_32k_commands.txt.
    ("timestral_synthetic8h_moirai_cov_32k_terms",
     "Timestral arm 3 synthetic8h_moirai_cov_32k (value space) · window 32,768 · batch 66\n"
     f"from synthetic8h_const at 80k (step 0 of the x axis) · {D2Z}", "#6a3d9a", "v"),
    ("timestral_moirai_cov8h_d2z_32k_terms",
     "Timestral moirai_cov8h_d2z_32k (value space) · window 32,768 · batch 64\n"
     f"from scratch · {D2Z}", "#0f8b8d", "^"),
    ("timestral_moirai_cov8h_d2z_terms",
     "Timestral moirai_cov8h_d2z (value space) · no convolution\n"
     "patch 32 · 8 layers · head trained with the backbone · Timestral score",
     "#8c564b", "D"),
]
BASE = "timestral_moirai_cov8h_d2z_terms"
BASE_BAND = ("moirai_cov8h_d2z ± noise threshold: the largest score gap between 2 seeds of our width-320 backbone "
             "at the stops 50k to 166k")
ORANGE = "timestral_w8192_align_cov_rep0_d2z80k"
TEST = (EXP / "results" / ORANGE / "head_test_80k" / "results" /
        f"score_{ORANGE}_80k_d2z15k_b4_384eda78.txt")
TEST_NAME = f"{EMA_FIXED} · the 80k save of the second stage with no L_rep, D2Z 15k head"
P2 = "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"
P2_NAME = (f"{EMA_FIXED} · phase 2 of the EMA-fixed width-192 run\n"
           "at its steps 10,000 and 80,000 · window 32,768 · batch 64\n"
           f"from the 80k save of the EMA-fixed width-192 run · {D2Z}\n"
           "head: D2Z 15k on 256 rows of 32,768 values")
P2_HUE = "#008a17"
# The pale series (the other comparisons): opacity PALE_ALPHA. The 3 width-192 runs, moirai_cov8h_d2z, its band
# and the open circles keep full colour.
PALE_ALPHA = 0.35
PALE = {"timestral_synthetic8h_moirai_cov_32k_terms", "timestral_moirai_cov8h_d2z_32k_terms",
        "timestral_w8192_align_rep1c_cov_d2z80k", "timestral_w8192_align_cov_rep0_d2z80k"}
# The 5 GM-CRPS points with one configuration that puts a difference of the table emaramp_w8192 beyond the noise
# threshold. Each stop file gives the GM-CRPS over the other 96 configurations: the line "Over the other 96" (the
# configuration with the largest CRPS ratio) or the car_parts/M/short line. side: the run that the value is for
# ("ramp": the EMA-ramp run of the file, "fixed": the EMA-fixed width-192 run).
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
# The 2 EMA-ramp runs: the Timestral decode (decode label "ts") in full colour, our decode (decode label "b4", the
# official scores) as a dotted line with hollow markers of the same hue.
RAMPS = (RAMP0, RAMP1)
RECORD = ("dotted line, hollow markers: the EMA-ramp run of the same color, the same heads, B4 score with our decode\n"
          "(our decode: no mirror average, no clamp at 0, no quantile cap, at most 448 latents per pass)")


def our_scores(run, decode="b4"):
    s = pd.read_csv(EXP / "results" / run / "scores.csv", dtype={"score_sha": str})
    return s[s.decode == decode].sort_values("stop_k")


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
    """Phase 2 of the EMA-fixed width-192 run at its own steps 10,000 and 80,000, at the context of 8,192 values."""
    s = pd.read_csv(EXP / "results" / P2 / "scores.csv", dtype={"score_sha": str})
    s = s[s.decode == "b4_c8192"].sort_values("stop_k")
    ax.plot(s.stop_k, s[f"gm_{metric}"], color=P2_HUE, marker="X", markersize=8, linewidth=1.0,
            linestyle="none", alpha=PALE_ALPHA, label=P.legend_name(P2, P2_NAME, " "), zorder=3.7)  # no score at 20k, 40k and 60k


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
        if stem == BASE:  # the noise band, around the moirai_cov8h_d2z line
            ax.fill_between(curve.stop_k, curve[col] - SC.NOISE[metric],
                            curve[col] + SC.NOISE[metric], color=hue, alpha=0.13, linewidth=0,
                            label=BASE_BAND, zorder=0)
    for run, name, hue, marker, width in OURS:
        s = our_scores(run, "ts" if run in RAMPS else "b4")
        ax.plot(s.stop_k, s[col], color=hue, marker=marker, markersize=5 if width < 2 else 6.5,
                linewidth=width, alpha=PALE_ALPHA if run in PALE else 1, label=P.legend_name(run, name, " "),
                zorder=3.5 if width < 2 else 3.8)
        if run in RAMPS:  # their official scores: the same heads with our decode
            r = our_scores(run)
            ax.plot(r.stop_k, r[col], color=hue, marker=marker, markersize=6, markerfacecolor="white",
                    markeredgewidth=1.2, linewidth=1.0, linestyle=":", zorder=3.6)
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
    fig, axes = plt.subplots(1, 2, figsize=(17, 10.6))
    fig.suptitle("Our 3 width-192 runs with 6 + 6 layers at window 8,192, with our decode and the Timestral decode, "
                 "context 8,192, all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    names = None
    for c, (metric, label) in enumerate(SC.METRICS):
        names = panel(axes[c], levels, metric, timestral) or names
        axes[c].set_title(f"{label}, lower is better", color=SC.INK, fontsize=10.5, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    handle = dict(zip(labels, handles))
    open_handle = plt.Line2D([0], [0], color=SC.INK2, marker="o", markersize=6.5, markerfacecolor="white",
                             markeredgewidth=1.4, linestyle="none")
    open_name = ("open circle (GM-CRPS): the point without one configuration\n("
                 + ", ".join(names[:-1]) + " or " + names[-1] + ")")
    handle[open_name] = open_handle
    handle[RECORD] = plt.Line2D([0], [0], color=SC.INK2, marker="o", markersize=6, markerfacecolor="white",
                                markeredgewidth=1.2, linewidth=1.0, linestyle=":")
    legend_name = {stem: name for stem, name, *_ in TIMESTRAL} | {run: P.legend_name(run, name, " ") for run, name, *_ in OURS}
    # Block 1 (left): moirai_cov8h_d2z, its band and the 3 width-192 runs, with the settings that they share in the title.
    verdict = [legend_name[BASE], BASE_BAND, legend_name[RAMP0], legend_name[RAMP1], RECORD, legend_name[FIXED],
               open_name]
    # Block 2 (right, top): the 2 Timestral-5M levels. Block 3 (right, below): the pale series.
    levels_names = [name for _, name, _ in SC.LEVELS]
    pale = [legend_name[k] for k in ("timestral_synthetic8h_moirai_cov_32k_terms", "timestral_moirai_cov8h_d2z_32k_terms",
                                     "timestral_w8192_align_rep1c_cov_d2z80k", "timestral_w8192_align_cov_rep0_d2z80k")]
    pale += [TEST_NAME, P.legend_name(P2, P2_NAME, " ")]
    top = 0.44  # the panels and their x labels end above this height (figure fraction)
    fig.tight_layout(rect=(0, top, 1, 0.97))
    style = dict(loc="upper left", frameon=False, fontsize=8.3, labelcolor=SC.INK, title_fontsize=8.8,
                 alignment="left")

    def block(names_, x, y, title=None):
        leg = fig.legend([handle[n] for n in names_], names_, bbox_to_anchor=(x, y), title=title, **style)
        leg.get_title().set_color(SC.INK)
        return leg
    block(verdict, 0.01, top - 0.01, SHARED)
    right = block(levels_names, 0.53, top - 0.01)
    fig.canvas.draw()
    below = right.get_window_extent().transformed(fig.transFigure.inverted()).y0
    block(pale, 0.53, below - 0.01, PALE_TITLE)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
