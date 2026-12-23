"""cf#513: the training loss terms of the runs of the base-model choice, in bins of 1,000 steps (preliminary curves,
before the heads). Run it again to update: python3 plot_training_curves.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CF = Path("/home/jupyter/cf_runs/cf-513")
OUT = Path(__file__).with_name("training_curves.png")
BIN = 1000
RUNS = [  # (code, run, hue, marker)
    ("[C]", "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", "#8d0765", "*"),
    ("[C+Lrep]", "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "#f781bf", "o"),
    ("[E]", "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#5d089b", "h"),
    ("[E+Lrep]", "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#f329f3", "d"),
    ("[S64]", "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#3b4cc0", "s"),
    ("[S128]", "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#e66101", "D"),
]
TERMS = [("l_align", "L_align"), ("sigreg_e", "SIGReg on e"), ("sigreg_h", "SIGReg on h"), ("l_rep", "L_rep")]


def losses(run):
    """The losses CSV of a run on elisa: the elisa part, then the box parts (_r2 after a resume), by step."""
    files = sorted(set((CF / "elisa_train" / run / "checkpoints").glob(f"{run}*_losses.csv")) |
                   set((CF / run / "checkpoints").glob(f"{run}*_losses.csv")))
    parts = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
    if not parts:
        return None
    d = pd.concat(parts).drop_duplicates("step", keep="last").sort_values("step")
    d["bin"] = (d.step // BIN) * BIN + BIN / 2
    return d.groupby("bin").mean(numeric_only=True).iloc[:-1]   # the last bin can be partial


def main():
    fig, axes = plt.subplots(1, len(TERMS), figsize=(21, 5.4))
    for code, run, hue, marker in RUNS:
        d = losses(run)
        if d is None:
            continue
        last = int(d.index.max() + BIN / 2)
        for ax, (col, _) in zip(axes, TERMS):
            if col in d and d[col].notna().any():
                ax.plot(d.index / 1000, d[col], color=hue, lw=2, label=f"{code} (to step {last:,})",
                        marker=marker, markevery=10, ms=7)
    for ax, (_, title) in zip(axes, TERMS):
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("training step (thousands)")
        ax.grid(color="#e7e7e7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 80)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=10.5)
    fig.suptitle(f"cf#513 · training loss terms (means of {BIN:,} steps), the runs of the base-model choice · "
                 "preliminary: the scores come from the heads", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(OUT, dpi=90)
    print(OUT)


if __name__ == "__main__":
    main()
