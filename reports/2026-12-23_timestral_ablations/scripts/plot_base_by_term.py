"""cf#513: the base models and their width-512 versions with muP, by horizon term: [C], [C+Lrep], [E], [E+Lrep], [F],
[F+Lrep]. GM-MASE (top) and GM-CRPS (bottom) for all terms, short, medium and long, at each head stop, context 32,768.
Hue: the model ([C] no sphere, [E] sphere, [F] sphere at width 512 with muP). Line: solid without L_rep, dashed with L_rep.
    python3 plot_base_by_term.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from plot_scores_by_horizon import ours_points

OUT = Path(__file__).parent
W = "timestral_w32768_"
RUNS = [("[C]", W + "d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", "#1b9e77", "-", "s"),
        ("[C+Lrep]", W + "d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "#1b9e77", "--", "D"),
        ("[E]", W + "d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#3b4cc0", "-", "o"),
        ("[E+Lrep]", W + "d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#3b4cc0", "--", "h"),
        ("[F]", W + "d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k", "#d95f02", "-", "^"),
        ("[F+Lrep]", W + "d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k", "#d95f02", "--", "v")]
TERMS = [("all", "all horizons (97)"), ("short", "short (55)"), ("medium", "medium (21)"), ("long", "long (21)")]


def main():
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), sharex=True)
    for row, metric in zip(axes, ("mase", "crps")):
        for ax, (term, title) in zip(row, TERMS):
            for code, run, hue, ls, marker in RUNS:
                pts = ours_points(run, "ts", term, metric)
                if pts:
                    ax.plot([k for k, _ in pts], [v for _, v in pts], color=hue, ls=ls, lw=2, marker=marker, ms=6,
                            label=f"{code} (stops {', '.join(str(k) for k, _ in pts)}k)")
            ax.set_title(f"GM-{metric.upper()} · {title}", fontsize=11)
            ax.set_xticks((10, 20, 40, 60, 80))
            ax.grid(color="#ececec")
            ax.spines[["top", "right"]].set_visible(False)
            if metric == "crps":
                ax.set_xlabel("head stop (thousands of steps)")
        row[0].set_ylabel(f"GM-{metric.upper()} (lower is better)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=10)
    fig.suptitle("cf#513 · the base models by horizon term, context 32,768 · hue: [C] no sphere (green), [E] sphere "
                 "(blue), [F] sphere at width 512 with muP (orange) · solid: no L_rep, dashed: with L_rep",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = OUT / "base_models_by_term.png"
    fig.savefig(out, dpi=100)
    print(out)


if __name__ == "__main__":
    main()
