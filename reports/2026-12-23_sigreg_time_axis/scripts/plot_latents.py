"""cf#528 figure 2: the latents and the forecast residual against the training step. Top row: 3 mean cosines of h and
the scale of h. Bottom row: c of r on the sphere (r = sphere(h) - f, the targets 0.72 and 1.44 of RSphere), c of r before the
sphere (r = h - f, the target 0.73 of Clean), cos(h, f) and the scale of f before the sphere.

Cosines (scripts/latent_position.py: 64 real windows, 2,048 patches each): results/latent_position.csv ([S64] from 10k),
results/latent_position_ema_80k.csv ([E+Lrep] and [F+Lrep] at 80k, scripts/measure_ema_cosines.sh),
the latent_position.csv of the results folder with sigregbatch1 and no sigregt1 in its name ([S64] at 1k and 5k), and
the latent_position.csv in the results folder of each run. The other measures (scripts/residual_variance.py, the same
windows): results/residual_variance.csv and residual_variance_before_sphere.csv ([S64], [E+Lrep] and [F+Lrep]), the
residual_variance*.csv files in the results folder of each run, and the residual_variance_ref.csv of the results folder
with sigreghsphere in its name ([S64] at 1k to 20k). For each run and stop, a measure takes its first value in the
order of SOURCES. RSphere λ=1/41 from 80k is a new run from the 80k save of RSphere λ=1/41, with a new D2Z of 80k
steps and --seed 2: its stop k is at step 80 + k, and its dashed line starts at the 80k point of RSphere λ=1/41 (the
same weights). RSphere λ=1/100 and λ=1/10 from 80k are the same new run from the 80k saves of RSphere λ=1/100 and
λ=1/10, and each of their dashed lines starts at the 80k point of the run with the same λ.
RSphere λ=1/41, detached target, is RSphere λ=1/41 from scratch with --align-stop-gradient true: its trainer stopped
at step 44,860 after the content check of its 40k save, then resumed from its 40k save to 80k (dotted, square markers).
RSphere λ=1/100, detached target, is RSphere λ=1/100 from scratch with the same flag: its trainer stopped at step 26,600
after the content check of its 20k save, then resumed from its 25k save to 80k (dotted, square markers). Run from this
folder:
    python3 plot_latents.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
STEM = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_"
RUN3B = STEM + "sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
RUN_F80 = RUN3B + "_from80k_seed2_d2z80k"
RUN_C144 = STEM + "sigregh0_sigregt1_sigregbatch1_sigregressphere1c144_b64_fb64_d2z80k"
RUN_L10 = STEM + "lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
RUN_L100 = STEM + "lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
RUN_L100F = RUN_L100 + "_from80k_seed2_d2z80k"
RUN_L10F = RUN_L10 + "_from80k_seed2_d2z80k"
RUN_SG = RUN3B.replace("_noteacher_", "_noteacher_sgtarget_")
RUN_SGL100 = RUN_L100.replace("_noteacher_", "_noteacher_sgtarget_")
RUN3CLEAN = STEM + "sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k"
RUN3B_L1 = STEM + "lalign1_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
RUN3CLEAN_L1 = STEM + "lalign1_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k"
S64_PARTS = STEM + "sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k"
S64_EARLY = STEM + "sigregh0_sigregbatch1_b64_fb64_d2z80k"
SOURCES = [("residual_variance.csv", None), ("residual_variance_before_sphere.csv", None),
           (f"{RUN3B}/residual_variance_parts.csv", None), (f"{RUN3B}/residual_variance_3sphere.csv", None),
           (f"{RUN3B}/residual_variance_ref.csv", "S64"), (f"{S64_PARTS}/residual_variance_ref.csv", "S64"),
           (f"{RUN3CLEAN}/residual_variance.csv", None), (f"{RUN3B_L1}/residual_variance.csv", None),
           (f"{RUN3CLEAN_L1}/residual_variance.csv", None), (f"{RUN_C144}/residual_variance.csv", None),
           (f"{RUN_L10}/residual_variance.csv", None),
           (f"{RUN_L100}/residual_variance.csv", None), (f"{RUN_F80}/residual_variance.csv", None),
           (f"{RUN_L100F}/residual_variance.csv", None), (f"{RUN_L10F}/residual_variance.csv", None),
           (f"{RUN_SG}/residual_variance.csv", None), (f"{RUN_SGL100}/residual_variance.csv", None)]
RUNS = ("S64", "rsphere_lambda100", "rsphere_lambda100_from80k", "rsphere_sgtarget_lambda100", "run3b",
        "rsphere_from80k", "rsphere_sgtarget", "rsphere_lambda10", "rsphere_lambda10_from80k", "run3sphere_lalign1",
        "rsphere_c144", "run3clean", "run3clean_lalign1")
HUE = {"S64": "#56b4e9", "rsphere_lambda100": "#e69f00", "rsphere_lambda100_from80k": "#e69f00", "run3b": "#d62728",
       "rsphere_from80k": "#d62728", "rsphere_sgtarget": "#d62728", "rsphere_sgtarget_lambda100": "#e69f00",
       "rsphere_lambda10": "#0072b2", "rsphere_lambda10_from80k": "#0072b2",
       "run3sphere_lalign1": "#ee7fac", "rsphere_c144": "#7b3294", "run3clean": "#bcbd22",
       "run3clean_lalign1": "#009e73"}
LABEL = {"S64": "[S64] (EMA teacher)", "rsphere_lambda100": "RSphere λ=1/100", "run3b": "RSphere λ=1/41",
         "rsphere_lambda100_from80k": "RSphere λ=1/100, new D2Z from 80k",
         "rsphere_from80k": "RSphere λ=1/41, new D2Z from 80k", "rsphere_lambda10": "RSphere λ=1/10",
         "rsphere_sgtarget": "RSphere λ=1/41, detached target",
         "rsphere_sgtarget_lambda100": "RSphere λ=1/100, detached target",
         "rsphere_lambda10_from80k": "RSphere λ=1/10, new D2Z from 80k", "run3sphere_lalign1": "RSphere λ=1/2",
         "rsphere_c144": "RSphere λ=1/41, c=1.44", "run3clean": "Clean λ=1/41", "run3clean_lalign1": "Clean λ=1/2"}
START = {"rsphere_from80k": "run3b", "rsphere_lambda100_from80k": "rsphere_lambda100",
         "rsphere_lambda10_from80k": "rsphere_lambda10"}
DASHED = set(START)
DOTTED = {"rsphere_sgtarget", "rsphere_sgtarget_lambda100"}
MARKER = {"rsphere_sgtarget": "s", "rsphere_sgtarget_lambda100": "s"}


def line_of(run):
    return ":" if run in DOTTED else "--" if run in DASHED else "-"
OTHERS, OTHER_HUE = ("E+Lrep", "F+Lrep"), "#7f7f7f"
COSINES = [("across_same_patch", "2 series, the same patch"), ("within_lag1", "lag 1 patch, one series"),
           ("within_lag512", "lag 512 patches, one series")]
MEASURES = [("h_sq_per_coordinate", "mean square of h per coordinate", "log", []),
            ("c", "c: variance of r = sphere(h) − f\n(dashed: the targets 0.72 and 1.44)", "log", [0.72, 1.44]),
            ("c_before_sphere", "c: variance of r = h − f, before\nthe sphere (dashed: the target 0.73)", "log", [0.73]),
            ("cos_h_f", "cos(h, forecast f)", "linear", []),
            ("f_before_sphere_sq_per_coordinate", "mean square of forecast f per coordinate,\nbefore the sphere", "log", [])]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140, 160])


def cosines():
    files = [RESULTS / "latent_position.csv", RESULTS / "latent_position_ema_80k.csv"] + [RESULTS / d / "latent_position.csv"
                                                 for d in (RUN3B, RUN_C144, RUN_L10, RUN_L100, RUN3CLEAN, RUN3B_L1,
                                                           RUN3CLEAN_L1, RUN_F80, RUN_L100F, RUN_L10F, RUN_SG,
                                                           RUN_SGL100)]
    early = pd.read_csv(RESULTS / S64_EARLY / "latent_position.csv")
    return pd.concat([pd.read_csv(f) for f in files] + [early[early.run == "S64"]])


def measures():
    """One row for each run and stop, with the first value of each column in the order of SOURCES."""
    frames = []
    for name, only in SOURCES:
        frame = pd.read_csv(RESULTS / name)
        frames.append(frame[frame.run == only] if only else frame)
    df = pd.concat(frames)
    df = df[df.run.isin(RUNS + OTHERS)].astype({"stop_k": int})
    return df.groupby(["run", "stop_k"], as_index=False, sort=False).first()


def lines(ax, df, column):
    for run in RUNS:
        d = df[df.run == run].dropna(subset=[column]).sort_values("stop_k")
        if run in DASHED:
            start = df[(df.run == START[run]) & (df.stop_k == 80)].dropna(subset=[column])
            d = pd.concat([start, d.assign(stop_k=d.stop_k + 80)])
        ax.plot(d.stop_k, d[column], color=HUE[run], lw=2, marker=MARKER.get(run, "o"), ms=4, ls=line_of(run))


def others(ax, df, column):
    d = df[df.run.isin(OTHERS)].dropna(subset=[column])
    ax.plot(d.stop_k, d[column], ls="none", marker="D", ms=5, color=OTHER_HUE)


def measure_panel(ax, df, column, title, scale, targets):
    style(ax)
    lines(ax, df, column)
    others(ax, df, column)
    for value in targets:
        ax.axhline(value, color=INK2, lw=1, ls="--")
    ax.set_yscale(scale)
    ax.set_title(title, fontsize=10, color=INK)


def legend(fig):
    handles = [plt.Line2D([], [], color=HUE[r], lw=2, ls=line_of(r), marker=MARKER.get(r), label=LABEL[r])
               for r in RUNS]
    handles += [plt.Line2D([], [], ls="none", marker="D", ms=5, color=OTHER_HUE,
                           label="[E+Lrep] and [F+Lrep] at 80k (EMA teacher)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))


def main():
    cos, df = cosines(), measures()
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.0))
    for ax, (column, title) in zip(axes[0], COSINES):
        style(ax)
        lines(ax, cos, column)
        others(ax, cos, column)
        ax.set_ylim(-0.12, 1.08)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_ylabel("mean cosine of h (patch latent)", fontsize=9, color=INK)
    for ax, spec in zip([axes[0, 3]] + list(axes[1]), MEASURES):
        measure_panel(ax, df, *spec)
    for ax in axes[1]:
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = HERE.parent / "plots" / "latent_cosine.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
