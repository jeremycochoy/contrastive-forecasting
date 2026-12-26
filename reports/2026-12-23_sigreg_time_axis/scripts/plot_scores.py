"""cf#528 figure 1: GM-MASE and GM-CRPS against the training step, the 8 runs against [S64].

Data: results/<run>/scores.csv (this PR) and the scores.csv of [S64] (the branch of cf#513). The band around
[S64] is the noise threshold of the paper figure: the largest gap between the 2 seeds of [E+Lrep] at one stop from
40k on (0.0186 GM-MASE, 0.0105 GM-CRPS, figures_cf513/README.md of the cf#513 branch). The 60k and 80k scores of
run 3b come from its resume (the _r4 saves). Run from this folder:
    python3 plot_scores.py
"""
import io
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RUN1 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k"
RUN2 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregbatch1_b64_fb64_d2z80k"
RUN3 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
        "_sigregres1_b64_fb64_d2z80k")
RUN3B = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
         "_sigregressphere1_b64_fb64_d2z80k")
RUN3C = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
         "_sigregressphere1_sigreghsphere_b64_fb64_d2z80k")
RUN3CLEAN = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
             "_sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
RUN3B_L1 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1"
            "_sigregbatch1_sigregressphere1_b64_fb64_d2z80k")
RUN3CLEAN_L1 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1"
                "_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_REF = ("origin/feature/contrastive-forecasting-513-sigrege01:"
           f"reports/2026-12-01_timestral_backbone/results/{S64}/scores.csv")
CONTEXTS = [("ts", "context 32,768"), ("ts_c8192", "context 8,192"), ("ts_c1024", "context 1,024")]
METRICS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
BAND = {"gm_mase": 0.0186, "gm_crps": 0.0105}
RUNS = ("S64", "run1", "run2", "run3", "run3b", "run3c", "run3clean", "run3sphere_lalign1", "run3clean_lalign1")
HUE = {"S64": "#3b4cc0", "run1": "#e66101", "run2": "#1b9e77", "run3": "#9c27b0", "run3b": "#d62728",
       "run3c": "#17becf", "run3clean": "#bcbd22", "run3sphere_lalign1": "#d62728", "run3clean_lalign1": "#bcbd22"}
LS = {"run3sphere_lalign1": "--", "run3clean_lalign1": "--"}
LABEL = {"S64": "[S64] (EMA teacher)", "run1": "run 1: along T, and on h", "run2": "run 2: along B",
         "run3": "run 3: along T and B, the residual at the scale of h",
         "run3b": "run 3b (3Sphere): along T and B, the residual on the sphere",
         "run3c": "run 3c: along T and B on sphere(h), the residual on the sphere",
         "run3clean": "3Clean: along T and B on h and f before the sphere, the residual before the sphere",
         "run3sphere_lalign1": "3Sphere@1: run 3b with L_align at 1",
         "run3clean_lalign1": "3Clean@1: 3Clean with L_align at 1"}
INK, GRID = "#191919", "#e6e6e6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def main():
    runs = {name: pd.read_csv(HERE.parent / "results" / d / "scores.csv")
            for name, d in [("run1", RUN1), ("run2", RUN2), ("run3", RUN3), ("run3b", RUN3B), ("run3c", RUN3C),
                            ("run3clean", RUN3CLEAN), ("run3sphere_lalign1", RUN3B_L1),
                            ("run3clean_lalign1", RUN3CLEAN_L1)]}
    csv = subprocess.run(["git", "show", S64_REF], capture_output=True, check=True).stdout
    runs["S64"] = pd.read_csv(io.BytesIO(csv))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True, sharey="row")
    for i, (metric, mname) in enumerate(METRICS):
        for j, (decode, cname) in enumerate(CONTEXTS):
            ax = axes[i, j]
            style(ax)
            b = runs["S64"][runs["S64"].decode == decode].sort_values("stop_k")
            ax.fill_between(b.stop_k, b[metric] - BAND[metric], b[metric] + BAND[metric], color=HUE["S64"],
                            alpha=0.2, lw=0, label="noise threshold")
            for name in RUNS:
                d = runs[name][runs[name].decode == decode].sort_values("stop_k")
                ax.plot(d.stop_k, d[metric], color=HUE[name], lw=2, marker="o", ms=4, label=LABEL[name],
                        ls=LS.get(name, "-"))
            ax.axhline(1.0, color="#8c8c8c", lw=1, ls=":")
            ax.set_xticks([10, 20, 40, 60, 80])
            if i == 0:
                ax.set_title(cname, fontsize=10, color=INK)
            if i == 1:
                ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(mname, fontsize=10, color=INK)
        axes[i, 0].annotate("seasonal naive = 1.0", (80, 1.0), textcoords="offset points", xytext=(0, -11),
                            fontsize=8, color="#8c8c8c", ha="right")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out = HERE.parent / "plots" / "scores.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
