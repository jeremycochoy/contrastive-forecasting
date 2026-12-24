"""cf#528 figure 1: GM-MASE and GM-CRPS against the training step, the new run against [S64].

Data: results/<run>/scores.csv (this PR) and the scores.csv of [S64] (the branch of cf#513). The grey band around
[S64] is the noise threshold of the paper figure: the largest gap between the 2 seeds of [E+Lrep] at one stop from
40k on (0.0186 GM-MASE, 0.0105 GM-CRPS, figures_cf513/README.md of the cf#513 branch). Run from this folder:
    python3 plot_scores.py
"""
import io
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
NEW = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_REF = ("origin/feature/contrastive-forecasting-513-sigrege01:"
           f"reports/2026-12-01_timestral_backbone/results/{S64}/scores.csv")
CONTEXTS = [("ts", "context 32,768"), ("ts_c8192", "context 8,192"), ("ts_c1024", "context 1,024")]
METRICS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
BAND = {"gm_mase": 0.0186, "gm_crps": 0.0105}
HUE_NEW, HUE_S64, INK, GRID = "#e66101", "#3b4cc0", "#191919", "#e6e6e6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def main():
    new = pd.read_csv(HERE.parent / "results" / NEW / "scores.csv")
    csv = subprocess.run(["git", "show", S64_REF], capture_output=True, check=True).stdout
    s64 = pd.read_csv(io.BytesIO(csv))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True, sharey="row")
    for i, (metric, mname) in enumerate(METRICS):
        for j, (decode, cname) in enumerate(CONTEXTS):
            ax = axes[i, j]
            style(ax)
            a = new[new.decode == decode].sort_values("stop_k")
            b = s64[s64.decode == decode].sort_values("stop_k")
            ax.fill_between(b.stop_k, b[metric] - BAND[metric], b[metric] + BAND[metric], color=HUE_S64,
                            alpha=0.2, lw=0, label="noise threshold")
            ax.plot(b.stop_k, b[metric], color=HUE_S64, lw=2, marker="o", ms=5, label="[S64]")
            ax.plot(a.stop_k, a[metric], color=HUE_NEW, lw=2, marker="o", ms=5,
                    label="no EMA teacher, SIGReg on time axis")
            ax.axhline(1.0, color="#8c8c8c", lw=1, ls=":")
            ax.set_xticks([10, 20, 40, 60, 80])
            if i == 0:
                ax.set_title(cname, fontsize=10, color=INK)
            if i == 1:
                ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(mname, fontsize=10, color=INK)
        axes[i, 0].annotate("seasonal naive = 1.0", (10, 1.0), textcoords="offset points", xytext=(2, 4),
                            fontsize=8, color="#8c8c8c")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="center left")
    fig.tight_layout()
    out = HERE.parent / "plots" / "scores.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
