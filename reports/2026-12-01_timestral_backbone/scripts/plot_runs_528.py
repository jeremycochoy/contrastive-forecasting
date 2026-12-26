"""cf#528: [S64] (EMA teacher), run 1 (no teacher, SIGReg on the time axis) and run 2 (no teacher, SIGReg at each
timestep across the batch, no pooled SIGReg on h). GM-MASE and GM-CRPS at the context 32,768 by stop, and 2 cosines of h.
The script reads files outside the repository: /home/jupyter/cf_runs/cf-528.
    python3 plot_runs_528.py
"""
import csv
import glob
import re
from pathlib import Path

import matplotlib.pyplot as plt

CF = Path("/home/jupyter/cf_runs/cf-528")
R1 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k"
R2 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregbatch1_b64_fb64_d2z80k"
R3 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregres1_b64_fb64_d2z80k"
ARMS = [("[S64]: EMA teacher", "S64", "#3b4cc0", "-", "o"),
        ("run 1: no teacher, SIGReg on the time axis", "run1", "#e66101", "--", "s"),
        ("run 2: no teacher, SIGReg at each timestep across the batch", "run2", "#5e3c99", ":", "^"),
        ("run 3: no teacher, SIGReg along T + along B + on the forecast residual (flaw: r off the sphere)", "run3", "#1b9e77", "-.", "D"),
        ("3Sphere (run 3b, resumed at 50k): run 3 with r on the sphere", "run3b", "#b8860b", "--", "v"),
        ("run 3c: run 3b with the T and B terms on sphere(h)", "run3c", "#d62728", "-", "X")]


# run 3 scores posted on PR #529 (comment 8056037524) before its score files reached elisa
R3B = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
R3C = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregressphere1_sigreghsphere_b64_fb64_d2z80k"
POSTED_3B = {10: (1.6413, 1.1202), 20: (1.6095, 1.1044), 40: (1.4389, 0.9797), 60: (1.2243, 0.8707), 80: (1.1518, 0.8199)}   # 60k, 80k: 3Sphere (3b resumed), the cf#528 message of 19:1x
POSTED_3C = {10: (1.4787, 1.0301), 20: (1.6535, 1.1284), 80: (1.5933, 1.1025)}
COS_3B = {5: (0.30, 0.48), 10: (0.30, 0.38), 20: (0.48, 0.53)}
COS_3C = {5: (0.31, 0.40), 10: (0.18, 0.39), 20: (0.32, 0.415)}
RUN3_POSTED = {10: (1.7796, 1.1994), 20: (1.7037, 1.1615), 40: (1.7946, 1.2085), 80: (1.8014, 1.2398)}   # posted on PR #529 (8056037524, 8057022715, the 80k message)


def box_scores(run, sha):
    out = {}
    for f in glob.glob(str(CF / run / "results" / f"score_{run}_*k_ts_{sha}.txt")):
        k = int(re.search(r"_(\d+)k_ts_", f)[1])
        text = open(f).read()
        out[k] = tuple(float(re.search(rf"GM-{m} \(97 configs\): ([\d.]+)", text)[1]) for m in ("MASE", "CRPS"))
    return out


def scores():
    s64 = {int(r["stop_k"]): (float(r["gm_mase"]), float(r["gm_crps"]))
           for r in csv.DictReader(open(CF / "s64_ref" / "scores.csv")) if r["decode"] == "ts"}
    return {"S64": s64, "run1": box_scores(R1, "6d0067a1"), "run2": box_scores(R2, "0efdb47f"), "run3": {**RUN3_POSTED, **box_scores(R3, "5271b73a")}, "run3b": {**POSTED_3B, **box_scores(R3B, "33e5df3d")}, "run3c": {**POSTED_3C, **box_scores(R3C, "c9239c99")}}


def cosines():
    out = {"S64": {}, "run1": {}, "run2": {}, "run3": {}, "run3b": {}, "run3c": {}}
    for path, rename in ((CF / "latent_position" / "latent_position.csv", {"new": "run1"}),
                         (CF / "runner2" / "logs" / "latent_position.csv", {}),
                         (CF / "runner3" / "logs" / "latent_position.csv", {}),
                         (CF / "runner3b" / "logs" / "latent_position.csv", {}),
                         (CF / "c_measure" / "3sphere" / "logs" / "latent_position.csv", {}),
                         (CF / "runner3c" / "logs" / "latent_position.csv", {})):
        for r in csv.DictReader(open(path)):
            run = rename.get(r["run"], r["run"])
            out[run][int(r["stop_k"])] = (float(r["across_same_patch"]), float(r["within_lag1"]))
    return out


def main():
    sc, co = scores(), cosines()
    fig, axes = plt.subplots(1, 4, figsize=(21, 5))
    for label, key, hue, ls, mk in ARMS:
        for ax, i in zip(axes[:2], (0, 1)):
            ks = sorted(sc[key])
            if not ks:
                continue
            ax.plot(ks, [sc[key][k][i] for k in ks], color=hue, ls=ls, marker=mk, lw=2, ms=7, label=label)
        for ax, i in zip(axes[2:], (0, 1)):
            ks = sorted(co[key])
            ax.plot(ks, [co[key][k][i] for k in ks], color=hue, ls=ls, marker=mk, lw=2, ms=7, label=label)
    titles = ("GM-MASE, context 32,768 (lower is better)", "GM-CRPS, context 32,768 (lower is better)",
              "cosine of h: 2 series at the same patch\n(1 = the same h for all series)",
              "cosine of h: 1 series, lag of 1 patch\n(1 = h does not change over time)")
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("step (thousands)")
        ax.grid(color="#ececec")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:2]:
        ax.axhline(1.0, color="#888888", lw=1, ls=(0, (2, 2)))
        ax.text(80, 1.01, "seasonal naive = 1.0", ha="right", va="bottom", fontsize=8.5, color="#666666")
    for ax in axes[2:]:
        ax.set_ylim(-0.1, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("cf#528: SIGReg in place of the EMA teacher, on [S64] (3 + 3 layers, width 64). Runs 1 and 2 collapse on the "
                 "axis that their SIGReg does not spread; runs 3 to 3c spread h on both axes but stay far from [S64]", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.11, 1, 0.93))
    out = Path(__file__).with_name("runs_528.png")
    fig.savefig(out, dpi=100)
    print(out)
    print({k: sorted(v) for k, v in sc.items()})


if __name__ == "__main__":
    main()
