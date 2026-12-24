"""cf#528 figure 3: the mean cosine of h between 2 different series at the same patch, against the training step.

Data: results/latent_position.csv (scripts/latent_position.py: 64 real windows, 2,048 patches, both runs at each
stop). Run from this folder:
    python3 plot_latents.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
HUE = {"new": "#e66101", "S64": "#3b4cc0"}
LABEL = {"new": "no EMA teacher, SIGReg on time axis", "S64": "[S64]"}
INK, GRID = "#191919", "#e6e6e6"


def main():
    df = pd.read_csv(HERE.parent / "results" / "latent_position.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    for run in ("S64", "new"):
        d = df[df.run == run].sort_values("stop_k")
        ax.plot(d.stop_k, d.across_same_patch, color=HUE[run], lw=2, marker="o", ms=5, label=LABEL[run])
    ax.set_xticks([10, 20, 40, 60, 80])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    ax.set_ylabel("mean cosine of h,\n2 series at the same patch", fontsize=9, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    fig.tight_layout()
    out = HERE.parent / "plots" / "latent_cosine.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
