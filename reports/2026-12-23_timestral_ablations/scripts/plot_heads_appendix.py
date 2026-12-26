"""cf#513: the forecast heads of the paper appendix on one frozen backbone ([E+Lrep] at 80k): GM-MASE and GM-CRPS by
term (short, medium, long) and over all terms, at the context 32,768. The script reads files outside the repository:
the score files in /home/jupyter/cf_runs/cf-513/<run>/results_box/. Run it again to update:
    python3 plot_heads_appendix.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_scores_by_horizon import BOXRES

OUT = Path(__file__).parent
RUN = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
HEADS = [("resblock, 15k steps", f"score_{RUN}_80k_ts_f2c21236.txt", "#0072b2"),
         ("resblock, 30k steps", f"score_{RUN}_80k_resblock30k_ts_f2c21236.txt", "#e69f00"),
         ("linear, 15k steps", f"score_{RUN}_80k_linear15k_ts_f2c21236.txt", "#009e73")]
TERMS = ("short", "medium", "long", "all")


def scores(name):
    """{term: (GM-MASE, GM-CRPS)} from a score file."""
    out, lines = {}, (BOXRES / RUN / "results_box" / name).read_text().splitlines()
    for line in lines:
        if line.startswith("GM-MASE (97"):
            out.setdefault("all", [None, None])[0] = float(line.split(":")[1])
        elif line.startswith("GM-CRPS (97"):
            out.setdefault("all", [None, None])[1] = float(line.split(":")[1])
        elif line.split(" ")[0] in TERMS[:3]:
            mase, crps = line.split("GM-MASE ")[1].split(", GM-CRPS ")
            out[line.split(" ")[0]] = [float(mase), float(crps)]
    return out


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(TERMS))
    for i, (label, name, hue) in enumerate(HEADS):
        s = scores(name)
        for ax, m in zip(axes, (0, 1)):
            vals = [s[t][m] for t in TERMS]
            ax.bar(x + (i - 1) * 0.26, vals, width=0.24, color=hue, label=label)
            for xx, v in zip(x + (i - 1) * 0.26, vals):
                ax.text(xx, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5)
    for ax, name in zip(axes, ("GM-MASE", "GM-CRPS")):
        ax.set_xticks(x, ["short (55)", "medium (21)", "long (21)", "all (97)"])
        ax.set_ylabel(f"{name} (lower is better)")
        ax.set_title(name)
        ax.grid(axis="y", color="#ececec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("forecast heads on one frozen backbone ([E+Lrep] at 80k) · GIFT-Eval by term, context 32,768, "
                 "Timestral decode", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    out = OUT / "heads_appendix.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
