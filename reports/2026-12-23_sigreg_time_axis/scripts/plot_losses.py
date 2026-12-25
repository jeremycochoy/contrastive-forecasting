"""cf#528 figure 2: L_align and the SIGReg terms of the 4 runs against the training step, one panel for each term.

Data: results/<run>/<run>_losses.csv.gz (this PR) and the 2 losses files of [S64] on origin/experiments (the base
file to step 20,000, the _r2 resume file from step 20,001). Each curve is the mean over 200 steps. The logged values
of the different SIGReg terms do not compare with each other: each term has its own count of samples. Run from this
folder:
    python3 plot_losses.py
"""
import gzip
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
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_DIR = f"origin/experiments:reports/2026-12-01_timestral_backbone/results/{S64}"
HUE = {"S64": "#3b4cc0", "run1": "#e66101", "run2": "#1b9e77", "run3": "#9c27b0"}
LABEL = {"S64": "[S64] (EMA teacher)", "run1": "no teacher, SIGReg along T", "run2": "no teacher, SIGReg along B",
         "run3": "no teacher, along T and B, and on the forecast residual"}
PANELS = [("l_align", "L_align"), ("sigreg_e", "SIGReg on e"), ("sigreg_h", "SIGReg on h"),
          ("sigreg_t", "SIGReg along T"), ("sigreg_batch", "SIGReg along B"),
          ("sigreg_residual", "SIGReg on the forecast residual")]
NOTE = ("The logged values of the different SIGReg terms do not compare with each other: "
        "each term has its own count of samples.")
INK, GRID = "#191919", "#e6e6e6"
WINDOW = 200


def smooth(df, col):
    s = df.set_index("step")[col].rolling(WINDOW, min_periods=1).mean()
    return s.index / 1000, s.values


def git_csv(path):
    raw = subprocess.run(["git", "show", path], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(gzip.decompress(raw)))


def main():
    runs = {name: pd.read_csv(HERE.parent / "results" / d / f"{d}_losses.csv.gz")
            for name, d in [("run1", RUN1), ("run2", RUN2), ("run3", RUN3)]}
    base = git_csv(f"{S64_DIR}/{S64}_losses.csv.gz")
    r2 = git_csv(f"{S64_DIR}/{S64}_r2_losses.csv.gz")
    runs["S64"] = pd.concat([base[base.step <= 20000], r2]).sort_values("step")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    for ax, (col, title) in zip(axes.flat, PANELS):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9)
        for run in ("S64", "run1", "run2", "run3"):
            if col in runs[run].columns:
                ax.plot(*smooth(runs[run], col), color=HUE[run], lw=1.4, label=LABEL[run])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    handles = [plt.Line2D([], [], color=HUE[r], lw=2, label=LABEL[r]) for r in ("S64", "run1", "run2", "run3")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.012, NOTE, ha="center", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    out = HERE.parent / "plots" / "loss_terms.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
