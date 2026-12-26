"""cf#513: the 2 small runs of 2026-12-25 against [S64], by horizon term (all, short, medium, long), GM-MASE (top) and
GM-CRPS (bottom), context 32,768, head stops 10k, 20k, 40k and 80k, log scale on x. A run with no score yet is left out.
The number left of a [S64+Lrep] point: [S64+Lrep] minus [S64]. The number right of a [S64-muP-1.45M] point:
[S64-muP-1.45M] minus [S128]. Through plot_scores_by_horizon.py, the script reads the files outside the repository
that the docstring of that script lists.
    python3 plot_small_runs.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from plot_scores_by_horizon import ours_points

OUT = Path(__file__).with_name("small_runs.png")
STOPS = (10, 20, 40, 80)
TERMS = [("all", "all horizons (97)"), ("short", "short (55)"), ("medium", "medium (21)"), ("long", "long (21)")]
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_LREP = "timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64_MUP = "timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
ARMS = [
    ("[S64]: L_align, width 64, 3 + 3 layers, 4 heads of 16 (0.37M)", S64, "#3b4cc0", "-", "s"),
    ("[S64+Lrep]: [S64] + L_rep 1, no trivial positive (0.37M)", S64_LREP, "#f329f3", "-", "d"),
    ("[S128]: [S64] at width 128, 8 heads of 16, no muP (1.45M)", S128, "#e66101", "-", "o"),
    ("[S64-muP-1.45M]: [S64] at width 128, 4 heads of 32, muP based on [S64] (1.45M)", S64_MUP, "#008856", "--", "^"),
]
PAIRS = [(S64_LREP, S64, -9, "right"), (S64_MUP, S128, 9, "left")]   # (run, its reference, x offset in points, side)


def points(run, term, metric):
    """{stop k: value} at the stops of STOPS only."""
    return {k: v for k, v in ours_points(run, "ts", term, metric) if k in STOPS}


def annotate_pairs(ax, term, metric):
    for run, reference, offset, side in PAIRS:
        ours, base = points(run, term, metric), points(reference, term, metric)
        for k in sorted(set(base) & set(ours)):
            ax.annotate(f"{ours[k] - base[k]:+.3f}", (k, ours[k]), textcoords="offset points", xytext=(offset, 0),
                        ha=side, va="center", fontsize=8, color="#191919")


def panel(ax, term, metric):
    for label, run, color, line, marker in ARMS:
        pts = points(run, term, metric)
        if pts:
            steps = sorted(pts)
            ax.plot(steps, [pts[k] for k in steps], color=color, lw=2, ls=line, marker=marker, ms=8, label=label)
    annotate_pairs(ax, term, metric)
    ax.set_xscale("log")
    ax.set_xticks(STOPS, [str(k) for k in STOPS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(7.2, 96)
    ax.margins(y=0.2)
    ax.grid(color="#ececec")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), sharex=True)
    for row, metric in zip(axes, ("mase", "crps")):
        for ax, (term, term_title) in zip(row, TERMS):
            panel(ax, term, metric)
            ax.set_title(f"GM-{metric.upper()} · {term_title}", fontsize=11)
            if metric == "crps":
                ax.set_xlabel("head stop (thousands of steps, log scale)")
        row[0].set_ylabel(f"GM-{metric.upper()} (lower is better)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=11)
    fig.suptitle("The small runs · context 32,768 · number left of a [S64+Lrep] point: [S64+Lrep] minus [S64] · "
                 "number right of a [S64-muP-1.45M] point: [S64-muP-1.45M] minus [S128]",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(OUT, dpi=100)
    print(OUT)


if __name__ == "__main__":
    main()
