"""cf#528 figure 2: the loss terms against the training step, the new run against [S64].

Data: results/<run>/<run>_losses.csv.gz (this PR) and the 2 losses files of [S64] on origin/experiments (the base
file to step 20,000, the _r2 resume file from step 20,001). Each curve is the mean over 200 steps. Run from this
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
NEW = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_DIR = f"origin/experiments:reports/2026-12-01_timestral_backbone/results/{S64}"
HUE_NEW, HUE_S64, INK, GRID = "#e66101", "#3b4cc0", "#191919", "#e6e6e6"
WINDOW = 200


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def smooth(df, col):
    s = df.set_index("step")[col].rolling(WINDOW, min_periods=1).mean()
    return s.index / 1000, s.values


def git_csv(path):
    raw = subprocess.run(["git", "show", path], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(gzip.decompress(raw)))


def main():
    new = pd.read_csv(HERE.parent / "results" / NEW / f"{NEW}_losses.csv.gz")
    base = git_csv(f"{S64_DIR}/{S64}_losses.csv.gz")
    r2 = git_csv(f"{S64_DIR}/{S64}_r2_losses.csv.gz")
    s64 = pd.concat([base[base.step <= 20000], r2]).sort_values("step")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
    ax = axes[0]
    style(ax)
    ax.plot(*smooth(s64, "l_align"), color=HUE_S64, lw=1.6, label="[S64]")
    ax.plot(*smooth(new, "l_align"), color=HUE_NEW, lw=1.6, label="no EMA teacher, SIGReg on time axis")
    ax.set_yscale("log")
    ax.set_title("L_align", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    style(ax)
    for col, ls, label in [("sigreg_e", "-", "e"), ("sigreg_h", "--", "h"), ("sigreg_t", ":", "time axis")]:
        if col in s64.columns:
            ax.plot(*smooth(s64, col), color=HUE_S64, lw=1.6, ls=ls)
        ax.plot(*smooth(new, col), color=HUE_NEW, lw=1.6, ls=ls, label=f"SIGReg on {label}")
    ax.set_yscale("log")
    ax.set_title("SIGReg terms", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    fig.tight_layout()
    out = HERE.parent / "plots" / "loss_terms.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
