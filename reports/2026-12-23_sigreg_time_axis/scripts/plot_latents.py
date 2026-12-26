"""cf#528 figure 3: 3 mean cosines of h, and its mean square per coordinate, against the training step.

One panel for each cosine (2 different series at the same patch, lag 1 patch in one series, lag 512 patches in one
series) and one panel for the scale of h. Cosines (scripts/latent_position.py: 64 real windows, 2,048 patches each):
results/latent_position.csv ([S64]) and the latent_position.csv in the results folder of RSphere and Clean at
λ=1/41 and λ=1/2. The scale of h (scripts/residual_variance.py, the same windows): results/residual_variance.csv
([S64] at 5k, 10k and 80k), the residual_variance*.csv in the results folders of the 4 runs (the
residual_variance_ref.csv of RSphere λ=1/41 gives [S64] at 1k), and the residual_variance_3sphere.csv of the resume
of RSphere λ=1/41 (scripts/measure3sphere.sh, the stops 55k to 80k). Run from this folder:
    python3 plot_latents.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RUN3B = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
         "_sigregressphere1_b64_fb64_d2z80k")
RUN3CLEAN = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
             "_sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
RUN3B_L1 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1"
            "_sigregbatch1_sigregressphere1_b64_fb64_d2z80k")
RUN3CLEAN_L1 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1"
                "_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
RUNS = ("S64", "run3b", "run3sphere_lalign1", "run3clean", "run3clean_lalign1")
HUE = {"S64": "#56b4e9", "run3b": "#d62728", "run3sphere_lalign1": "#ee7fac", "run3clean": "#bcbd22",
       "run3clean_lalign1": "#009e73"}
LABEL = {"S64": "[S64] (EMA teacher)",
         "run3b": "RSphere λ=1/41: along T and B, the residual on the sphere",
         "run3sphere_lalign1": "RSphere λ=1/2",
         "run3clean": "Clean λ=1/41: along T and B on h and f before the sphere, the residual before the sphere",
         "run3clean_lalign1": "Clean λ=1/2"}
PANELS = [("across_same_patch", "2 series, the same patch"), ("within_lag1", "lag 1 patch, one series"),
          ("within_lag512", "lag 512 patches, one series")]
INK, GRID = "#191919", "#e6e6e6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_xticks([10, 20, 40, 60, 80])


def cosines():
    top = pd.read_csv(HERE.parent / "results" / "latent_position.csv")
    frames = [top] + [pd.read_csv(HERE.parent / "results" / d / "latent_position.csv")
                      for d in (RUN3B, RUN3CLEAN, RUN3B_L1, RUN3CLEAN_L1)]
    df = pd.concat(frames)
    return df[df.stop_k >= 10]


def h_scale():
    """The mean square of h per coordinate at each stop, from the residual_variance CSV files."""
    r = HERE.parent / "results"
    frames = [pd.read_csv(p) for p in
              [r / "residual_variance.csv", r / RUN3B / "residual_variance_ref.csv",
               r / RUN3B / "residual_variance_parts.csv",
               r / RUN3B / "residual_variance_3sphere.csv",
               r / RUN3CLEAN / "residual_variance.csv", r / RUN3B_L1 / "residual_variance.csv",
               r / RUN3CLEAN_L1 / "residual_variance.csv"]]
    df = pd.concat(frames)[["run", "stop_k", "h_sq_per_coordinate"]]
    df = df[df.run.isin(RUNS)].drop_duplicates(["run", "stop_k"])
    return df.astype({"stop_k": int})


def main():
    cos, scale = cosines(), h_scale()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    for ax, (col, title) in zip(axes.flat, PANELS):
        style(ax)
        for run in RUNS:
            d = cos[cos.run == run].sort_values("stop_k")
            ax.plot(d.stop_k, d[col], color=HUE[run], lw=2, marker="o", ms=4)
        ax.set_ylim(-0.12, 1.08)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_ylabel("mean cosine of h", fontsize=9, color=INK)
    ax = axes[1, 1]
    style(ax)
    for run in RUNS:
        d = scale[scale.run == run].sort_values("stop_k")
        ax.plot(d.stop_k, d.h_sq_per_coordinate, color=HUE[run], lw=2, marker="o", ms=4)
    ax.set_yscale("log")
    ax.set_title("the scale of h", fontsize=10, color=INK)
    ax.set_ylabel("mean square of h per coordinate", fontsize=9, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    handles = [plt.Line2D([], [], color=HUE[r], lw=2, label=LABEL[r]) for r in RUNS]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.105, 1, 1))
    out = HERE.parent / "plots" / "latent_cosine.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
