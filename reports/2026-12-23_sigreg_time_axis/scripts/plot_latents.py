"""cf#528 figure 3: 3 mean cosines of h against the training step, the 3 runs against [S64].

One panel for each cosine: 2 different series at the same patch, lag 1 patch in one series, and lag 512 patches in
one series. Data (scripts/latent_position.py: 64 real windows, 2,048 patches each): results/latent_position.csv ([S64]
and run 1) and the latent_position.csv in the results folder of run 2 and of run 3. Run from this folder:
    python3 plot_latents.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RUN2 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregbatch1_b64_fb64_d2z80k"
RUN3 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
        "_sigregres1_b64_fb64_d2z80k")
HUE = {"S64": "#3b4cc0", "run1": "#e66101", "run2": "#1b9e77", "run3": "#9c27b0"}
LABEL = {"S64": "[S64] (EMA teacher)", "run1": "no teacher, SIGReg along T", "run2": "no teacher, SIGReg along B",
         "run3": "no teacher, along T and B,\nand on the forecast residual"}
PANELS = [("across_same_patch", "2 series, the same patch"), ("within_lag1", "lag 1 patch, one series"),
          ("within_lag512", "lag 512 patches, one series")]
INK, GRID = "#191919", "#e6e6e6"


def main():
    top = pd.read_csv(HERE.parent / "results" / "latent_position.csv")
    top.loc[top.run == "new", "run"] = "run1"
    df = pd.concat([top, pd.read_csv(HERE.parent / "results" / RUN2 / "latent_position.csv"),
                    pd.read_csv(HERE.parent / "results" / RUN3 / "latent_position.csv")])
    df = df[df.stop_k >= 10]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True, sharey=True)
    for ax, (col, title) in zip(axes, PANELS):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9)
        for run in ("S64", "run1", "run2", "run3"):
            d = df[df.run == run].sort_values("stop_k")
            ax.plot(d.stop_k, d[col], color=HUE[run], lw=2, marker="o", ms=4, label=LABEL[run])
        ax.set_xticks([10, 20, 40, 60, 80])
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    axes[0].set_ylim(-0.12, 1.08)
    axes[0].set_ylabel("mean cosine of h", fontsize=10, color=INK)
    axes[2].legend(fontsize=7, frameon=False, loc="center right")
    fig.tight_layout()
    out = HERE.parent / "plots" / "latent_cosine.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
