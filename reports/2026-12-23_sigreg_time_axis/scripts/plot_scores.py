"""cf#528 figure 1: GM-MASE and GM-CRPS against the training step, the 12 runs against [S64].

Data: results/<run>/scores.csv (this PR) and the scores.csv of [S64] (the branch of cf#513). The band around
[S64] is the noise threshold of the cf#513 report (its details.json, noise_thresholds): the largest absolute score gap
between 2 seeds of one backbone training (width 320) at the same stop, over the stops 50k to 166k, 0.0186 GM-MASE and
0.0105 GM-CRPS (reports/2026-11-28_reconstruction_head/results/step4_noise.csv, the rows new head). The 60k and 80k scores of
RSphere λ=1/41 come from its resume (the _r4 saves). RSphere λ=1/41 from 80k is a new run from the 80k save of RSphere
λ=1/41, with a new D2Z of 80k steps and --seed 2: its stop k is at step 80 + k. Its dashed line starts at the control head
(the hollow diamond): the 80k save of RSphere λ=1/41 with the head setup of the new run,
results/<RSphere λ=1/41>/head_check_c2d3a0da/scores.csv. RSphere λ=1/100 and λ=1/10 from 80k are the same new run
from the 80k saves of RSphere λ=1/100 and λ=1/10. Each of their dashed lines starts at the 80k point of the run with the
same λ: the 2 runs of one λ have the same head setup.
RSphere λ=1/41, detached target, is RSphere λ=1/41 from scratch with --align-stop-gradient true: its trainer stopped
at step 44,860 after the content check of its 40k save, then resumed from its 40k save to 80k: its 60k and 80k scores
come from the _r2 saves (dotted, square markers). RSphere λ=1/100, detached target, is RSphere λ=1/100 from scratch with
the same flag: its trainer stopped at step 26,600 after the content check of its 20k save, then resumed from its 25k
save to 80k: its 40k, 60k and 80k scores come from the _r2 saves (dotted, square markers). With --detach, the figure has
only [S64] and the 2 λ with and without the detached target, in plots/scores_detach.png. Run from this folder:
    python3 plot_scores.py [--detach]
"""
import io
import subprocess
import sys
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
S64_REF = ("origin/feature/contrastive-forecasting-513-sigrege01:"
           f"reports/2026-12-01_timestral_backbone/results/{S64}/scores.csv")
CONTEXTS = [("ts", "context 32,768"), ("ts_c8192", "context 8,192"), ("ts_c1024", "context 1,024")]
METRICS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
BAND = {"gm_mase": 0.0186, "gm_crps": 0.0105}
RUNS = ("S64", "rsphere_lambda100", "rsphere_lambda100_from80k", "rsphere_sgtarget_lambda100", "run3b",
        "rsphere_from80k", "rsphere_sgtarget", "rsphere_lambda10", "rsphere_lambda10_from80k", "run3sphere_lalign1",
        "rsphere_c144", "run3clean", "run3clean_lalign1")
DETACH = ("S64", "rsphere_lambda100", "rsphere_sgtarget_lambda100", "run3b", "rsphere_sgtarget")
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
DASHED = {"rsphere_from80k", "rsphere_lambda100_from80k", "rsphere_lambda10_from80k"}
DOTTED = {"rsphere_sgtarget", "rsphere_sgtarget_lambda100"}
MARKER = {"rsphere_sgtarget": "s", "rsphere_sgtarget_lambda100": "s"}


def line_of(run):
    return ":" if run in DOTTED else "--" if run in DASHED else "-"
INK, GRID = "#191919", "#e6e6e6"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def from80k(start, scores):
    return pd.concat([start, scores.assign(stop_k=scores.stop_k + 80)])


def main(names=RUNS, out=HERE.parent / "plots" / "scores.png"):
    runs = {name: pd.read_csv(HERE.parent / "results" / d / "scores.csv")
            for name, d in [("run3b", RUN3B), ("rsphere_c144", RUN_C144), ("rsphere_lambda10", RUN_L10),
                            ("rsphere_lambda100", RUN_L100), ("run3clean", RUN3CLEAN), ("run3sphere_lalign1", RUN3B_L1),
                            ("run3clean_lalign1", RUN3CLEAN_L1), ("rsphere_sgtarget", RUN_SG),
                            ("rsphere_sgtarget_lambda100", RUN_SGL100)]}
    csv = subprocess.run(["git", "show", S64_REF], capture_output=True, check=True).stdout
    runs["S64"] = pd.read_csv(io.BytesIO(csv))
    f80 = pd.read_csv(HERE.parent / "results" / RUN_F80 / "scores.csv")
    control = pd.read_csv(HERE.parent / "results" / RUN3B / "head_check_c2d3a0da" / "scores.csv")
    runs["rsphere_from80k"] = from80k(control, f80)
    for name, d in [("rsphere_lambda100", RUN_L100F), ("rsphere_lambda10", RUN_L10F)]:
        start = runs[name][runs[name].stop_k == 80]
        runs[f"{name}_from80k"] = from80k(start, pd.read_csv(HERE.parent / "results" / d / "scores.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 5.9), sharex=True, sharey="row")
    for i, (metric, mname) in enumerate(METRICS):
        for j, (decode, cname) in enumerate(CONTEXTS):
            ax = axes[i, j]
            style(ax)
            b = runs["S64"][runs["S64"].decode == decode].sort_values("stop_k")
            ax.fill_between(b.stop_k, b[metric] - BAND[metric], b[metric] + BAND[metric], color=HUE["S64"],
                            alpha=0.2, lw=0, label="noise threshold")
            for name in names:
                d = runs[name][runs[name].decode == decode].sort_values("stop_k")
                ax.plot(d.stop_k, d[metric], color=HUE[name], lw=2, marker=MARKER.get(name, "o"),
                        ms=8 if name in MARKER else 4, zorder=3 if name in MARKER else 2, ls=line_of(name),
                        label=LABEL[name])
            c = control[control.decode == decode]
            ax.plot(c.stop_k, c[metric], ls="none", marker="D", ms=8, mfc="none", mec=HUE["run3b"], mew=1.5,
                    label="RSphere λ=1/41 at 80k, control head")
            ax.axhline(1.0, color="#8c8c8c", lw=1, ls=":", label="seasonal naive = 1.0")
            ax.set_xticks([10, 20, 40, 60, 80] + ([100, 120, 140, 160] if DASHED & set(names) else []))
            if i == 0:
                ax.set_title(cname, fontsize=10, color=INK)
            if i == 1:
                ax.set_xlabel("step (thousands)", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(mname, fontsize=10, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    if "--detach" in sys.argv[1:]:
        main(DETACH, HERE.parent / "plots" / "scores_detach.png")
    else:
        main()
