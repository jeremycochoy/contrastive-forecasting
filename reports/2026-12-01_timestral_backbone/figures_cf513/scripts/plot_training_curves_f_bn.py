"""cf#513: the training loss terms of [F] and [F+Lrep] against [E] and [E+Lrep], and of the contrastive
reference against its runs with no representation positive and with matched negatives and no representation positive, in
bins of 1,000 steps. Run it again to update:
    python3 plot_training_curves_f_bn.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from plot_training_curves import BIN, losses

OUT = Path(__file__).parent
F_RUNS = [  # (code, run, hue, marker)
    ("[E]", "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#5d089b", "h"),
    ("[E+Lrep]", "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#f329f3", "d"),
    ("[F]", "timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k", "#0072b2", "^"),
    ("[F+Lrep]", "timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k", "#e69f00",
     "v"),
]
F_TERMS = [("l_align", "L_align", False), ("sigreg_e", "SIGReg on e", True), ("sigreg_h", "SIGReg on h", True),
           ("l_rep", "L_rep", False)]
C_RUNS = [
    ("contrastive reference", "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#0072b2", "^"),
    ("matched negatives, no representation positive", "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
     "#e69f00", "v"),
    ("no representation positive", "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#009e73", "s"),
]
C_TERMS = [("l_joint", "L_joint (the contrastive loss)", False), ("cos_forecast", "cosine of the forecast positive", False),
           ("cos_latent", "cosine of the representation positive", False), ("sigreg_e", "SIGReg on e", True),
           ("sigreg_h", "SIGReg on h", True)]


def draw(runs, terms, title, name):
    fig, axes = plt.subplots(1, len(terms), figsize=(5.2 * len(terms), 5.4))
    for code, run, hue, marker in runs:
        d = losses(run)
        if d is None:
            continue
        last = int(d.index.max() + BIN / 2)
        for ax, (col, _, _) in zip(axes, terms):
            if col in d and d[col].notna().any():
                ax.plot(d.index / 1000, d[col], color=hue, lw=2, label=f"{code} (to step {last:,})",
                        marker=marker, markevery=10, ms=7)
    for ax, (_, label, log) in zip(axes, terms):
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("training step (thousands)")
        ax.grid(color="#e7e7e7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 80)
        if log:
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), frameon=False, fontsize=10.5)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    out = OUT / name
    fig.savefig(out, dpi=90)
    print(out)


def main():
    draw(F_RUNS, F_TERMS, f"cf#513 · training loss terms (means of {BIN:,} steps): [F] and [F+Lrep] (width 512, muP based "
         "on [E]) against [E] and [E+Lrep] (width 256) · our SIGReg grows with sqrt(width): at width 512 it is sqrt(2) "
         "times the value of latents of the same shape", "training_curves_F.png")
    draw(C_RUNS, C_TERMS, f"cf#513 · training loss terms (means of {BIN:,} steps): the contrastive reference, its run with "
         "matched negatives and no representation positive, and its run with no representation positive (the contrastive loss "
         "with the sphere)", "training_curves_contrastive.png")


if __name__ == "__main__":
    main()
