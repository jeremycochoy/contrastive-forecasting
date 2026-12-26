"""cf#513: [L9-Fixed] (9 + 9 layers, Depth-muP) against [L9] (9 + 9 layers, the CompleteP residual scale) and
[E+Lrep] (6 + 6 layers): GM-MASE (top) and GM-CRPS (bottom) by stop at the contexts 32,768, 8,192 and 1,024, log
scale on x. Through plot_scores_by_horizon, the script reads files outside the repository (the branch clone and the
box copies on elisa).
    python3 plot_l9fixed_scores.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from plot_scores_by_horizon import REF_L, ours_points

RUNS = [("[E+Lrep]: 6 + 6 layers", REF_L, "#f329f3", "-", "d"),
        ("[L9]: 9 + 9 layers, CompleteP residual scale (branches x 6/9)",
         "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k", "#1b9e77", ":", "P"),
        ("[L9-Fixed]: 9 + 9 layers, Depth-muP (branches and block rate x 0.82)",
         "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k", "#0072b2", "-", "o")]
CONTEXTS = [("32,768", "ts"), ("8,192", "ts_c8192"), ("1,024", "ts_c1024")]
TICKS = (10, 20, 40, 80, 130)


def panel(ax, decode, metric):
    for label, run, hue, ls, mk in RUNS:
        pts = [(k, v) for k, v in ours_points(run, decode, "all", metric) if k in TICKS]
        if pts:
            ax.plot([k for k, _ in pts], [v for _, v in pts], color=hue, ls=ls, marker=mk, lw=2, ms=8, label=label)
    ax.set_xscale("log")
    ax.set_xticks(TICKS, [str(k) for k in TICKS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(color="#ececec")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for row, metric in zip(axes, ("mase", "crps")):
        for ax, (context, decode) in zip(row, CONTEXTS):
            panel(ax, decode, metric)
            ax.set_title(f"GM-{metric.upper()} · context {context}", fontsize=11)
            if metric == "crps":
                ax.set_xlabel("training step (thousands, log scale)")
        row[0].set_ylabel(f"GM-{metric.upper()}, all horizons (lower is better)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False, fontsize=11)
    fig.suptitle("[L9-Fixed] against [L9] and [E+Lrep] · noise threshold at 32,768 (the largest gap of 2 seeds of the width-320 backbone at one stop, 50k to 166k): "
                 "0.0186 GM-MASE, 0.0105 GM-CRPS", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = Path(__file__).with_name("l9fixed_scores.png")
    fig.savefig(out, dpi=100)
    print(out)


if __name__ == "__main__":
    main()
