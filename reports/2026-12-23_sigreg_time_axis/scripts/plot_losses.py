"""cf#528 figure 2: L_align and the SIGReg terms of the 8 runs and [S64] against the training step, one panel for each term.
The terms of 3Clean and 3Clean@1 on f (sigreg_f_t, sigreg_f_batch) go as dotted and dash-dot lines into the panels
of the terms along T and B. 3Sphere@1 and 3Clean@1 (L_align at 1) are dashed, in the hue of their base run.

Data: results/<run>/<run>_losses.csv.gz (this PR) and the 2 losses files of [S64] on origin/experiments (the base
file to step 20,000, the _r2 resume file from step 20,001). Run 3b also has 2 files: the base file to step 50,000
and the _r4 resume file from step 50,001. Each curve is the mean over 200 steps. The logged values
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
S64_DIR = f"origin/experiments:reports/2026-12-01_timestral_backbone/results/{S64}"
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
            for name, d in [("run1", RUN1), ("run2", RUN2), ("run3", RUN3), ("run3b", RUN3B), ("run3c", RUN3C),
                            ("run3clean", RUN3CLEAN), ("run3sphere_lalign1", RUN3B_L1),
                            ("run3clean_lalign1", RUN3CLEAN_L1)]}
    base = git_csv(f"{S64_DIR}/{S64}_losses.csv.gz")
    r2 = git_csv(f"{S64_DIR}/{S64}_r2_losses.csv.gz")
    runs["S64"] = pd.concat([base[base.step <= 20000], r2]).sort_values("step")
    r4 = pd.read_csv(HERE.parent / "results" / RUN3B / f"{RUN3B}_r4_losses.csv.gz")
    b = runs["run3b"]
    runs["run3b"] = pd.concat([b[b.step <= 50000], r4]).sort_values("step")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    for ax, (col, title) in zip(axes.flat, PANELS):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9)
        for run in RUNS:
            if col in runs[run].columns:
                ax.plot(*smooth(runs[run], col), color=HUE[run], lw=1.4, label=LABEL[run], ls=LS.get(run, "-"))
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=INK)
    for ax, col in [(axes.flat[3], "sigreg_f_t"), (axes.flat[4], "sigreg_f_batch")]:
        ax.plot(*smooth(runs["run3clean"], col), color=HUE["run3clean"], lw=1.4, ls=":")
        ax.plot(*smooth(runs["run3clean_lalign1"], col), color=HUE["run3clean_lalign1"], lw=1.4, ls="-.")
    for ax in axes[1]:
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    handles = [plt.Line2D([], [], color=HUE[r], lw=2, ls=LS.get(r, "-"), label=LABEL[r]) for r in RUNS]
    handles.append(plt.Line2D([], [], color=HUE["run3clean"], lw=2, ls=":",
                              label="3Clean: the same term on f (dotted)"))
    handles.append(plt.Line2D([], [], color=HUE["run3clean_lalign1"], lw=2, ls="-.",
                              label="3Clean@1: the same term on f (dash-dot)"))
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.008, NOTE, ha="center", fontsize=7.5, color=INK)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    out = HERE.parent / "plots" / "loss_terms.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
