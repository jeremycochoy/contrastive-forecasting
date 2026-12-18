"""GM-MASE and GM-CRPS of all our L_align runs, with the Timestral run moirai_cov8h_d2z (window 8,192, no convolution)
as the baseline.

    python3 plot_scores_l_align.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_l_align.png: 4 panels, all 97 configurations. The columns: GM-MASE and
GM-CRPS. The rows: the full context of each run on top, the context of 1,024 values below. Each legend
entry starts with the code name and the tag of the run, if any (legend_name of plot_scores_p32.py). Then it gives
the teacher momentum of the run: "EMA ramp 0.99995 to 1" (--ema-schedule ramp, the
default) or "EMA fixed at 0.99995" (--ema-schedule constant). Then it gives the facts of the run: the
window, the width, the heads and the layers (line 2, line 3 for phase 2), the rows, L_rep, the start point of the weights (from
scratch or from a save), and the rate schedule with its warmup. Left legend: the runs with the EMA ramp. Right legend: the runs with the EMA
fixed, the baseline and the 80k line. The x axis counts the training steps from the random start: a
run from a save continues the steps of the save that it starts from (80k), so the 10k stop of a second
stage is at 90k, and the 2 scored stops of phase 2 of the EMA-fixed width-192 run (its steps 10,000 and 80,000)
are at 90k and 160k. The baseline: the Timestral run moirai_cov8h_d2z (value space, window 8,192, from
scratch, D2Z 80k), scored at the context of 8,192 values only
(results/timestral_moirai_cov8h_d2z_terms.csv). The 2 Timestral-5M levels (context 8,192) are in
the top panels only. Our scores: results/scores.csv and results/<run>/scores.csv.

The 11 runs of plots/scores_p32.png (the 3 patch-32 runs, the 8 + 8-layer window-8,192 run at patch 16 and the 8 + 8-layer
window-32,768 run of code c74fa6a4, the 2 EMA-ramp runs at window 8,192 of code 3c5e53e4, the window-32,768 runs at
patch 16 and at width 256, the width-256 run with forecast blocks of up to 1,024 values and the patch-32 run with
forecast blocks of up to 1,024 values) have the Timestral decode: the decode labels ts (full context) and ts_c1024. Their hues and markers are those of plots/scores_p32.png.
Each other run has B4 with our decode. The 2 EMA-ramp runs also have B4 with our decode (the rows b4 and b4_c1024,
their official scores): plots/scores_stage2_w8192.png.

The 2 second stages and phase 2 of the EMA-fixed width-192 run are pale (opacity 0.35), as in
plots/scores_stage2_w8192.png. At full opacity (results/palette_opening.txt, parts 2 and 3):
- the hue of the second stage with no L_rep (#e8890c) is near the hue of the window-32,768 run with no L_rep (#f47230)
- the hue of phase 2 (#008a17) is near the hue of the window-32,768 run at patch 16 (#006820)

At each stop, the 2 stars have the x positions of SHIFT of plot_scores_p32.py (the 5-point star 1.5k to the left of
the stop, the 4-point star 1.5k to the right), thus you can see both stars.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import plot_scores_p32 as P  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
OUT = EXP / "plots" / "scores_l_align.png"
WARM_CONST = "rate: 10k warmup to 1e-3, then constant"
WARM_D2Z = "rate: 10k warmup to 1e-3, then linear to 0 at 80k (D2Z)"
REAL = "real rows + 10 % composite + 10 % crossfade"
STAGE2_ROWS = "rows 206 real (covariates) / 8 ARMA / 19 composite / 23 crossfade (arm 3 shares)"
D192H8_ROWS = "rows 212 real (covariates) / 8 ARMA / 16 composite / 20 crossfade (moirai_cov8h_d2z shares)"
EMA_RAMP = "EMA ramp 0.99995 to 1"    # --ema-schedule ramp (the default)
EMA_FIXED = "EMA fixed at 0.99995"     # --ema-schedule constant
NO_POSITIVE = "L_rep 1, positive pair removed"  # --rep-weight 1 --rep-positive constant
D192H8 = "width 192, 8 heads of 24, 6 + 6 layers"
D192H8_L8 = "width 192, 8 heads of 24, 8 + 8 layers"
D256H8 = "width 256, 8 heads of 32, 6 + 6 layers"
W32K_ROWS = "rows 53 real (covariates) / 2 ARMA / 4 composite / 5 crossfade (moirai_cov8h_d2z shares)"
TS_DECODE = "Timestral decode"
W320 = "width 320, 5 heads of 64, 6 + 6 layers"  # train.py _OURS (line 65) and a.heads = a.width // 64 (line 285)
TS_WIDTH = "width 192, 8 heads of 24, 8 layers"   # results/timestral_moirai_cov8h_d2z_model.txt line 4
RUNS = [  # (run, scores file, offset of the steps (k), full-context decode, 1,024 decode, legend, hue, marker, hollow, width)
    ("timestral_dhf8_align", "scores.csv", 0, "b4", "b4",
     f"{EMA_RAMP} · L_align, horizons 1 to 8, L_rep 0.1 · window 1,024\n{W320}\n{REAL} · from scratch · {WARM_CONST}",
     "#9e9e9e", "o", False, 1.5),
    ("timestral_query_align", "scores.csv", 0, "b4", "b4",
     f"{EMA_RAMP} · L_align, horizons 1 to 4, L_rep 0.1 · window 1,024\n{W320}\n{REAL} · from scratch · {WARM_CONST}",
     "#555555", "s", False, 1.5),
    ("timestral_w4096_align", "scores.csv", 0, "b4", "b4_c1024",
     f"{EMA_RAMP} · L_align, horizons 1 to 32, L_rep 0.1 · window 4,096\n{W320}\n{REAL} · from scratch · {WARM_CONST}",
     "#1f77b4", "^", False, 1.5),
    ("timestral_w4096_align_cov_rep1c", "timestral_w4096_align_cov_rep1c/scores.csv", 0, "b4", "b4_c1024",
     f"{EMA_RAMP} · L_align, horizons 1 to 32, {NO_POSITIVE} · window 4,096 · covariates\n{W320}\n"
     f"{REAL} · from scratch · {WARM_CONST}",
     "#0f8b8d", "v", False, 1.5),
    # The 2 EMA-ramp runs at window 8,192, the 5 runs of code c74fa6a4, the window-32,768 runs at patch 16 and at
    # width 256, and the 2 runs of code e2c14843 with forecast blocks of up to 1,024 values: the Timestral decode
    # (decode labels ts and ts_c1024).
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
     "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, no L_rep · window 8,192\n{D192H8}\n{D192H8_ROWS}\nfrom scratch · {WARM_D2Z} · {TS_DECODE}",
     "#1b2a8a", "P", False, 2.2),
    ("timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
     "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, {NO_POSITIVE} · window 8,192\n{D192H8}\n{D192H8_ROWS}\nfrom scratch · {WARM_D2Z} · "
     f"{TS_DECODE}", "#8a7a00", "h", False, 2.2),
    ("timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k",
     "timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, no L_rep · window 32,768 · batch 64 · patch 32\n{D192H8}\n{W32K_ROWS}\n"
     f"from scratch · {WARM_D2Z} · {TS_DECODE}", "#f47230", "P", False, 2.2),
    ("timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k",
     "timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, {NO_POSITIVE} · window 32,768 · batch 64 · patch 32\n{D192H8}\n{W32K_ROWS}\n"
     f"from scratch · {WARM_D2Z} · {TS_DECODE}", "#6a4ce2", "h", False, 2.2),
    ("timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k",
     "timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, {NO_POSITIVE} · window 8,192 · patch 32\n{D192H8_L8}\n{D192H8_ROWS}\n"
     f"from scratch · {WARM_D2Z} · {TS_DECODE}", "#22bbff", "o", False, 2.2),
    ("timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k",
     "timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, {NO_POSITIVE} · window 8,192 · patch 16\n{D192H8_L8}\n{D192H8_ROWS}\n"
     f"from scratch · {WARM_D2Z} · {TS_DECODE}", "#ec4647", "s", False, 2.2),
    ("timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k",
     "timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, no L_rep · window 32,768 · batch 64 · patch 16\n{D192H8}\n{W32K_ROWS}\n"
     f"from scratch · {WARM_D2Z} · {TS_DECODE}", "#006820", "s", False, 2.2),
    ("timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k",
     "timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, no L_rep · window 32,768 · batch 64 · patch 32\n{D256H8}\n{W32K_ROWS}\n"
     f"from scratch · {WARM_D2Z} · {TS_DECODE}", "#e060e8", "D", False, 2.2),
    # The hue and the marker of plots/scores_p32.png (BLOCK_HUE of plot_scores_p32.py).
    ("timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k",
     "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, no L_rep · window 32,768 · batch 64 · patch 16 · forecast blocks of up to 1,024 values\n"
     f"{D256H8}\n{W32K_ROWS}\nfrom scratch · {WARM_D2Z} · {TS_DECODE}",
     "#8d0765", "*", False, 2.2),
    # The 8 + 8-layer window-32,768 run: the hue and the marker of plots/scores_p32.png (L8_HUE and L8_MARKER).
    ("timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k",
     "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, {NO_POSITIVE} · window 32,768 · batch 64 · patch 16 · forecast blocks of up to 1,024 values\n"
     f"{D192H8_L8}\n{W32K_ROWS}\nfrom scratch · {WARM_D2Z} · {TS_DECODE}",
     P.L8_HUE, P.L8_MARKER, False, 2.2),
    # The patch-32 run with forecast blocks of up to 1,024 values: the hue and the marker of plots/scores_p32.png
    # (FB32_HUE and FB32_MARKER of plot_scores_p32.py).
    ("timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k",
     "timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k/scores.csv", 0, "ts", "ts_c1024",
     f"{EMA_RAMP} · L_align, no L_rep · window 32,768 · batch 64 · patch 32 · forecast blocks of up to 1,024 values\n"
     f"{D256H8}\n{W32K_ROWS}\nfrom scratch · {WARM_D2Z} · {TS_DECODE}",
     P.FB32_HUE, P.FB32_MARKER, False, 2.2),
    ("timestral_w8192_align_rep1c_synth", "timestral_w8192_align_rep1c_synth/scores.csv", 0, "b4", "b4_c1024",
     f"{EMA_FIXED} · L_align, {NO_POSITIVE} · window 8,192 · synthetic rows only\n{W320}\n"
     f"from scratch · {WARM_CONST} · its 80k save starts the 2 second stages",
     "#c2187a", "o", True, 1.5),
    ("timestral_w8192_align_rep1c_cov_d2z80k", "timestral_w8192_align_rep1c_cov_d2z80k/scores.csv", 80, "b4",
     "b4_c1024", f"{EMA_FIXED} · L_align, {NO_POSITIVE} · window 8,192\n{W320}\n{STAGE2_ROWS}\n"
     f"from the 80k save of the synthetic run · {WARM_D2Z}", "#c2187a", "o", False, 1.5),
    ("timestral_w8192_align_cov_rep0_d2z80k", "timestral_w8192_align_cov_rep0_d2z80k/scores.csv", 80, "b4",
     "b4_c1024", f"{EMA_FIXED} · L_align, no L_rep · window 8,192\n{W320}\n{STAGE2_ROWS}\n"
     f"from the 80k save of the synthetic run · {WARM_D2Z}", "#e8890c", "s", False, 1.5),
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k",
     "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k/scores.csv", 0, "b4", "b4_c1024",
     f"{EMA_FIXED} · L_align, no L_rep · window 8,192\n{D192H8}\n{D192H8_ROWS}\n"
     f"from scratch · {WARM_D2Z}", "#770000", "P", False, 1.5),
    ("timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k",
     "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k/scores.csv", 80, "b4", "b4_c1024",
     f"{EMA_FIXED} · phase 2 of the EMA-fixed width-192 run:\nL_align, no L_rep · window 32,768 · batch 64\n"
     f"{D192H8}\n"
     "rows 53 real (covariates) / 2 ARMA / 4 composite / 5 crossfade (moirai_cov8h_d2z shares)\n"
     f"from the 80k save of the EMA-fixed width-192 run · {WARM_D2Z}", "#008a17", "X", False, 1.5),
]
TIMESTRAL = ("timestral_moirai_cov8h_d2z_terms",
             f"Timestral moirai_cov8h_d2z (value space) · no convolution · window 8,192\n{TS_WIDTH}\n{D192H8_ROWS}\n"
             f"from scratch · {WARM_D2Z} · scored at the context of 8,192 values only", "#8c564b", "D")
START_LINE = "80k: the save that starts the 2 second stages"
HORIZONS = "horizons 1 to N: each forecast block in training has a random length of 1 to N patches"
OTHER_DECODE = "Our other L_align runs: B4 score, our decode."
# --conv-kernel, default 3, in train.py of each code of these runs (f7afc6e3, 1080cb66, 76227923, 0ea3a758, b587ca3f,
# 8b6a790b, 5642826f, fa01ce5e, 384eda78, 3c5e53e4, c74fa6a4): no command sets it.
CONV = "All our runs: the depthwise causal convolution of kernel 3 before the time attention"
# The 2 second stages and phase 2 of the EMA-fixed width-192 run: pale, as in plot_scores_stage2_w8192.py (PALE_ALPHA).
PALE_ALPHA = 0.35
PALE = {"timestral_w8192_align_rep1c_cov_d2z80k", "timestral_w8192_align_cov_rep0_d2z80k",
        "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"}


def scores(file, run, decode):
    s = pd.read_csv(EXP / "results" / file, dtype={"score_sha": str})
    s = s[(s.run == run) & (s.decode == decode)] if "run" in s else s[s.decode == decode]
    return s.sort_values("stop_k")


def panel(ax, levels, metric, row, baseline):
    SC.style(ax)
    if row == 0:  # the 2 Timestral-5M references have scores at the context of 8,192 values only
        for key, name, hue in SC.LEVELS:
            level = levels[(key, "all", metric)]
            ax.axhline(level, color=hue, linewidth=1.1, linestyle=(0, (5, 3)), label=name, zorder=1)
    for run, file, offset, full, short, name, hue, marker, hollow, width in RUNS:
        s = scores(file, run, full if row == 0 else short)
        face = {"markerfacecolor": "white"} if hollow else {}
        stops = list(s.stop_k)
        line = P.joined(stops) if set(stops) <= set(P.STOPS) else "-"  # the runs with a constant rate after the warmup have other planned stops
        ax.plot(P.xs(run, list(s.stop_k + offset)), s[f"gm_{metric}"], color=hue, marker=marker, linestyle=line,
                markersize=10 if marker in ("*", P.L8_MARKER) else 5.5 if width < 2 else 6.5, linewidth=width,
                label=P.legend_name(run, name, " "),
                alpha=PALE_ALPHA if run in PALE else 1, zorder=3 if width < 2 else 3.4, **face)
    if row == 0:
        ax.plot(baseline.stop_k, baseline[f"gm_{metric}"], color=TIMESTRAL[2], marker=TIMESTRAL[3],
                markersize=5.5, linewidth=1.5, linestyle=(0, (4, 2)), label=TIMESTRAL[1], zorder=2.5)
    ax.axvline(80, color=SC.INK2, linewidth=0.8, linestyle=":", label=START_LINE, zorder=0)
    ax.set_xticks([10, 25, 50, 75, 80, 100, 120, 140, 160],
                  ["10k", "25k", "50k", "75k", "", "100k", "120k", "140k", "160k"], fontsize=7.5)
    ax.set_xlim(0, 172)


def main():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    baseline = pd.read_csv(EXP / "results" / f"{TIMESTRAL[0]}.csv")
    baseline = baseline[baseline.term == "all"].sort_values("stop_k")
    fig, grid = plt.subplots(3, 2, figsize=(18, 16.0), gridspec_kw={"height_ratios": [1, 1, 1.2]})
    axes, legend_axes = grid[:2], grid[2]
    fig.suptitle("All our L_align runs and the Timestral run moirai_cov8h_d2z (window 8,192, no convolution), "
                 "all 97 configurations",
                 x=0.01, ha="left", color=SC.INK, fontsize=12)
    for c, (metric, label) in enumerate(SC.METRICS):
        for r, context in enumerate(("full context (the window of the run)", "context of 1,024 values")):
            ax = axes[r, c]
            panel(ax, levels, metric, r, baseline)
            ax.set_title(f"{label}, {context}", color=SC.INK, fontsize=10.5, loc="left")
            ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("Training steps from the random start", color=SC.INK2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in legend_axes:
        ax.axis("off")
    # Left: the 2 levels and the runs with the EMA ramp. Right: the runs with the EMA fixed, the baseline
    # and the 80k line.
    fixed = {P.legend_name(run, name, " ") for run, *_, name, _, _, _, _ in RUNS if name.startswith(EMA_FIXED)}
    left = [i for i, name in enumerate(labels) if name not in fixed and name != TIMESTRAL[1] and name != START_LINE]
    right = [i for i in range(len(labels)) if i not in left]
    # The last 3 lines of the left legend, with no mark: the definition of "horizons 1 to N", the decode
    # of the runs with no "Timestral decode" in their name and the convolution of all our runs.
    blank = plt.Line2D([], [], linestyle="none")
    for ax, items in ((legend_axes[0], [(handles[i], labels[i]) for i in left]
                       + [(blank, HORIZONS), (blank, OTHER_DECODE), (blank, CONV)]),
                      (legend_axes[1], [(handles[i], labels[i]) for i in right])):
        ax.legend(*zip(*items), loc="upper left", frameon=False, fontsize=8.3, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
