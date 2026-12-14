"""GM-MASE and GM-CRPS of the 2 second stages at each scored stop, against Timestral arm 3.

    python3 plot_scores_stage2_w8192.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_stage2_w8192.png: 2 panels (GM-MASE, GM-CRPS), all 97 configurations at the
full context of 8,192 values. Lines: the 2 second stages (window 8,192, decode b4,
results/<run>/scores.csv) and Timestral arm 3 synthetic8h_moirai_cov_32k (window 32,768, step 0
to 80k, results/timestral_synthetic8h_moirai_cov_32k_terms.csv). Flat levels: the released
Timestral-5M and our best Timestral-5M training (results/timestral_refs.csv), with the noise band
of the best training. The hues: the 2 run hues and the arm 3 hue give a worst OKLab Delta E of
13.5 (CVD) and 18.7 (normal vision) with the best-training blue (validate_palette.js of the
dataviz skill). The released level stays the neutral dashed black of the other figures.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
ARM3_CSV = EXP / "results" / "timestral_synthetic8h_moirai_cov_32k_terms.csv"
OUT = EXP / "plots" / "scores_stage2_w8192.png"
STAGE2 = [  # (run, legend name, hue, marker)
    ("timestral_w8192_align_rep1c_cov_d2z80k",
     "Second stage: L_align, L_rep weight 1, window 8,192", "#c2187a", "o"),
    ("timestral_w8192_align_cov_rep0_d2z80k",
     "Second stage: L_align, no L_rep, window 8,192", "#e8890c", "s"),
]
ARM3 = ("Timestral arm 3 synthetic8h_moirai_cov_32k (value space, window 32,768,\n"
        "the same row shares; step 0 = synthetic8h_const at 80k)")
ARM3_HUE = "#6a3d9a"


def our_scores(run):
    s = pd.read_csv(EXP / "results" / run / "scores.csv", dtype={"score_sha": str})
    return s[s.decode == "b4"].sort_values("stop_k")


def panel(ax, levels, metric, arm3):
    SC.style(ax)
    for key, name, hue in SC.LEVELS:
        level = levels[(key, "all", metric)]
        ax.axhline(level, color=hue, linewidth=1.2, linestyle=(0, (5, 3)), label=name, zorder=1)
        if key == "best":
            ax.axhspan(level - SC.NOISE[metric], level + SC.NOISE[metric], color=hue, alpha=0.10,
                       linewidth=0, label="Our best training ± noise threshold", zorder=0)
    col = f"gm_{metric}"
    ax.plot(arm3.stop_k, arm3[col], color=ARM3_HUE, marker="v", markersize=6, linewidth=1.4,
            label=ARM3, zorder=3)
    for run, name, hue, marker in STAGE2:
        s = our_scores(run)
        ax.plot(s.stop_k, s[col], color=hue, marker=marker, markersize=5, linewidth=1.6,
                label=name, zorder=3.5)
    ax.set_xticks(range(0, 81, 10),
                  ["0"] + [f"{k}k" for k in range(10, 81, 10)], fontsize=7.5)
    ax.set_xlim(-3, 83)
    ax.set_xlabel("Training step", color=SC.INK2, fontsize=9)


def main():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    arm3 = pd.read_csv(ARM3_CSV)
    arm3 = arm3[arm3.term == "all"].sort_values("stop_k")
    fig, grid = plt.subplots(2, 2, figsize=(13, 6.6), gridspec_kw={"height_ratios": [1, 0.34]})
    axes, legend_axes = grid[0], grid[1]
    fig.suptitle("The second stages: scores with the full context of 8,192 values, "
                 "all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    for c, (metric, label) in enumerate(SC.METRICS):
        panel(axes[c], levels, metric, arm3)
        axes[c].set_title(f"{label}, lower is better", color=SC.INK, fontsize=10.5, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    for c in range(2):
        legend_axes[c].axis("off")
    legend_axes[0].legend(handles, labels, loc="upper left", frameon=False, fontsize=8.5,
                          labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
