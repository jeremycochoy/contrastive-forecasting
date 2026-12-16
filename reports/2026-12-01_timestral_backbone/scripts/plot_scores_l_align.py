"""GM-MASE and GM-CRPS of all our L_align runs, with the Timestral run at window 8,192 as the baseline.

    python3 plot_scores_l_align.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_l_align.png: 4 panels, all 97 configurations. The columns: GM-MASE and
GM-CRPS. The rows: the full context of each run on top, the context of 1,024 values below. Each legend entry gives the facts
of the run: the window, the rows, L_rep, the start point of the weights (from scratch or from a
save), and the rate schedule with its warmup. The x axis counts the training steps from the random
start: a run from a save continues the steps of the save that it starts from (80k), so the 10k stop
of a second stage is at 90k, and the one scored stop of phase 2 of the width-192 run (its step
80,000) is at 160k. The baseline: the Timestral run moirai_cov8h_d2z (value space, window 8,192, from
scratch, D2Z 80k), scored at the context of 8,192 values only
(results/timestral_moirai_cov8h_d2z_terms.csv). The 2 Timestral-5M levels (context 8,192) are in
the top panels only. Our scores: results/scores.csv and results/<run>/scores.csv.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
OUT = EXP / "plots" / "scores_l_align.png"
WARM_CONST = "rate: 10k warmup to 1e-3, then constant"
WARM_D2Z = "rate: 10k warmup to 1e-3, then linear to 0 at 80k (D2Z)"
REAL = "real rows + 10 % composite + 10 % crossfade"
STAGE2_ROWS = "rows 206 real (covariates) / 8 ARMA / 19 composite / 23 crossfade (arm 3 shares)"
D192H8_ROWS = "rows 212 real (covariates) / 8 ARMA / 16 composite / 20 crossfade (moirai_cov8h_d2z shares)"
RUNS = [  # (run, scores file, offset of the steps (k), full-context decode, 1,024 decode, legend, hue, marker, hollow)
    ("timestral_dhf8_align", "scores.csv", 0, "b4", "b4",
     f"L_align, horizons 1 to 8, L_rep 0.1 · window 1,024 · {REAL}\nfrom scratch · {WARM_CONST} · EMA ramp",
     "#9e9e9e", "o", False),
    ("timestral_query_align", "scores.csv", 0, "b4", "b4",
     f"L_align, horizons 1 to 4, L_rep 0.1 · window 1,024 · {REAL}\nfrom scratch · {WARM_CONST} · EMA ramp",
     "#555555", "s", False),
    ("timestral_w4096_align", "scores.csv", 0, "b4", "b4_c1024",
     f"L_align, L_rep 0.1 · window 4,096 · {REAL}\nfrom scratch · {WARM_CONST} · EMA ramp",
     "#1f77b4", "^", False),
    ("timestral_w4096_align_cov_rep1c", "timestral_w4096_align_cov_rep1c/scores.csv", 0, "b4", "b4_c1024",
     f"L_align, L_rep 1 · window 4,096 · {REAL}, covariates\nfrom scratch · {WARM_CONST} · EMA ramp",
     "#0f8b8d", "v", False),
    ("timestral_w8192_align_rep1c_synth", "timestral_w8192_align_rep1c_synth/scores.csv", 0, "b4", "b4_c1024",
     "L_align, L_rep 1 · window 8,192 · synthetic rows only\n"
     f"from scratch · {WARM_CONST} · EMA constant · its 80k save starts the 2 runs below",
     "#c2187a", "o", True),
    ("timestral_w8192_align_rep1c_cov_d2z80k", "timestral_w8192_align_rep1c_cov_d2z80k/scores.csv", 80, "b4",
     "b4_c1024", f"L_align, L_rep 1 · window 8,192 · {STAGE2_ROWS}\n"
     f"from the 80k save of the synthetic run · {WARM_D2Z} · EMA constant", "#c2187a", "o", False),
    ("timestral_w8192_align_cov_rep0_d2z80k", "timestral_w8192_align_cov_rep0_d2z80k/scores.csv", 80, "b4",
     "b4_c1024", f"L_align, no L_rep · window 8,192 · {STAGE2_ROWS}\n"
     f"from the 80k save of the synthetic run · {WARM_D2Z} · EMA constant", "#e8890c", "s", False),
    ("timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k",
     "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k/scores.csv", 0, "b4", "b4_c1024",
     f"L_align, no L_rep · width 192, 8 heads of 24, 6+6 · window 8,192 · {D192H8_ROWS}\n"
     f"from scratch · {WARM_D2Z} · EMA constant", "#d62728", "P", False),
    ("timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k",
     "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k/scores.csv", 80, "b4", "b4_c1024",
     "Phase 2 of the width-192 run: L_align, no L_rep · window 32,768 · batch 64 · "
     "rows 53 real (covariates) / 2 ARMA / 4 composite / 5 crossfade (moirai_cov8h_d2z shares)\n"
     f"from the 80k save of the width-192 run · {WARM_D2Z} · EMA constant", "#008a17", "X", False),
]
TIMESTRAL = ("timestral_moirai_cov8h_d2z_terms",
             f"Timestral moirai_cov8h_d2z (value space) · window 8,192 · {D192H8_ROWS}\n"
             f"from scratch · {WARM_D2Z} · scored at the context of 8,192 values only", "#8c564b", "D")
START_LINE = "80k: the save that starts the 2 second stages"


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
    for run, file, offset, full, short, name, hue, marker, hollow in RUNS:
        s = scores(file, run, full if row == 0 else short)
        face = {"markerfacecolor": "white"} if hollow else {}
        ax.plot(s.stop_k + offset, s[f"gm_{metric}"], color=hue, marker=marker, markersize=5.5,
                linewidth=1.5, label=name, zorder=3, **face)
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
    fig, grid = plt.subplots(3, 2, figsize=(18, 13.5), gridspec_kw={"height_ratios": [1, 1, 0.78]})
    axes, legend_axes = grid[:2], grid[2]
    fig.suptitle("All our L_align runs and the Timestral run at window 8,192, all 97 configurations",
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
    half = 7  # left: the 2 levels and the 5 runs thru the synthetic one. Right: the other 4 runs, the baseline and the 80k line
    legend_axes[0].legend(handles[:half], labels[:half], loc="upper left", frameon=False, fontsize=8.3,
                          labelcolor=SC.INK)
    legend_axes[1].legend(handles[half:], labels[half:], loc="upper left", frameon=False, fontsize=8.3,
                          labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=140)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
