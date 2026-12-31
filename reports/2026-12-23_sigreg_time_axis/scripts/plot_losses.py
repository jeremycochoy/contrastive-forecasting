"""cf#528 figure 3: L_align and the SIGReg terms of the 12 runs and [S64] against the training step, one panel for each term.
Only [S64] has the pooled SIGReg on h, and only Clean λ=1/41 and Clean λ=1/2 have the 2 terms on f.

Data: results/<run>/<run>_losses.csv.gz (this PR) and the 2 losses files of [S64] on origin/experiments (the base
file to step 20,000, the _r2 resume file from step 20,001). RSphere also has 2 files: the base file, trimmed to
step 50,000, and the _r4 resume file from step 50,001. RSphere λ=1/41 from 80k is a new run from the 80k save of
RSphere λ=1/41, with a new D2Z of 80k steps and --seed 2: its step k is at step 80,000 + k (dashed). RSphere λ=1/100
and λ=1/10 from 80k are the same new run from the 80k saves of RSphere λ=1/100 and λ=1/10 (dashed).
RSphere λ=1/41, detached target, is RSphere λ=1/41 from scratch with --align-stop-gradient true (dotted): its trainer
stopped at step 44,860 after the content check of its 40k save, then resumed from its 40k save to 80k (the _r2 file from
step 40,001). RSphere λ=1/100, detached target, is RSphere λ=1/100 from scratch with the same flag (dotted): its trainer
stopped at step 26,600 after the content check of its 20k save, then resumed from its 25k save to 80k (the _r2 file from
step 25,001). Each curve is the mean over 200
steps. The logged values of the different SIGReg terms do not compare with each other: each term has its own count of
samples (the JSON says it). Run from this folder:
    python3 plot_losses.py
"""
import gzip
import io
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RUN3B = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
         "_sigregressphere1_b64_fb64_d2z80k")
RUN_C144 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1"
            "_sigregbatch1_sigregressphere1c144_b64_fb64_d2z80k")
RUN_L10 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign9_sigregh0_sigregt1"
           "_sigregbatch1_sigregressphere1_b64_fb64_d2z80k")
RUN_L100 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lambda0p01_sigregh0_sigregt1"
            "_sigregbatch1_sigregressphere1_b64_fb64_d2z80k")
RUN3CLEAN = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1"
             "_sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
RUN3B_L1 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1"
            "_sigregbatch1_sigregressphere1_b64_fb64_d2z80k")
RUN3CLEAN_L1 = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_sigregt1"
                "_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
RUN_F80 = RUN3B + "_from80k_seed2_d2z80k"
RUN_L100F = RUN_L100 + "_from80k_seed2_d2z80k"
RUN_L10F = RUN_L10 + "_from80k_seed2_d2z80k"
RUN_SG = RUN3B.replace("_noteacher_", "_noteacher_sgtarget_")
RUN_SGL100 = RUN_L100.replace("_noteacher_", "_noteacher_sgtarget_")
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_DIR = f"origin/experiments:reports/2026-12-01_timestral_backbone/results/{S64}"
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
PANELS = [("l_align", "L_align"), ("sigreg_e", "SIGReg on e"), ("sigreg_h", "SIGReg on h"),
          ("sigreg_residual", "SIGReg on the forecast residual"), ("sigreg_t", "SIGReg on h along T"),
          ("sigreg_batch", "SIGReg on h along B"), ("sigreg_f_t", "SIGReg on f along T"),
          ("sigreg_f_batch", "SIGReg on f along B")]
DASHED = {"rsphere_from80k", "rsphere_lambda100_from80k", "rsphere_lambda10_from80k"}
DOTTED = {"rsphere_sgtarget", "rsphere_sgtarget_lambda100"}
MARKER = {"rsphere_sgtarget": "s", "rsphere_sgtarget_lambda100": "s"}


def line_of(run):
    return ":" if run in DOTTED else "--" if run in DASHED else "-"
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
            for name, d in [("run3b", RUN3B), ("rsphere_c144", RUN_C144), ("rsphere_lambda10", RUN_L10),
                            ("rsphere_lambda100", RUN_L100), ("run3clean", RUN3CLEAN), ("run3sphere_lalign1", RUN3B_L1),
                            ("run3clean_lalign1", RUN3CLEAN_L1), ("rsphere_sgtarget", RUN_SG),
                            ("rsphere_sgtarget_lambda100", RUN_SGL100)]}
    base = git_csv(f"{S64_DIR}/{S64}_losses.csv.gz")
    r2 = git_csv(f"{S64_DIR}/{S64}_r2_losses.csv.gz")
    runs["S64"] = pd.concat([base[base.step <= 20000], r2]).sort_values("step")
    r4 = pd.read_csv(HERE.parent / "results" / RUN3B / f"{RUN3B}_r4_losses.csv.gz")
    b = runs["run3b"]
    runs["run3b"] = pd.concat([b[b.step <= 50000], r4]).sort_values("step")
    for name, d, last in [("rsphere_sgtarget", RUN_SG, 40000), ("rsphere_sgtarget_lambda100", RUN_SGL100, 25000)]:
        resume = pd.read_csv(HERE.parent / "results" / d / f"{d}_r2_losses.csv.gz")
        runs[name] = pd.concat([runs[name][runs[name].step <= last], resume]).sort_values("step")
    for name, d in [("rsphere_from80k", RUN_F80), ("rsphere_lambda100_from80k", RUN_L100F),
                    ("rsphere_lambda10_from80k", RUN_L10F)]:
        new = pd.read_csv(HERE.parent / "results" / d / f"{d}_losses.csv.gz")
        runs[name] = new.assign(step=new.step + 80000)
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.4), sharex=True)
    for ax, (col, title) in zip(axes.flat, PANELS):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9)
        for run in RUNS:
            if col in runs[run].columns:
                ax.plot(*smooth(runs[run], col), color=HUE[run], lw=1.4, ls=line_of(run),
                        label=LABEL[run])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
    handles = [plt.Line2D([], [], color=HUE[r], lw=2, ls=line_of(r), label=LABEL[r]) for r in RUNS]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out = HERE.parent / "plots" / "loss_terms.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
