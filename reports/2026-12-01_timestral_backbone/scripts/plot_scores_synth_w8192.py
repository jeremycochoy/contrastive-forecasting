"""plots/scores_synth_w8192.png: the window 4,096 scorecard plus the 2 runs on synthetic rows.

Lines: our runs, trained in latent space (the runs of plots/scores_w4096.png and the
2 runs on synthetic rows at window 8,192). Flat dashed levels: the Timestral models,
trained in value space, with synthetic8h_const at 320k, in the hue of
our synthetic L_align run. An open circle at 155k marks the one stop with a D2Z 15k
head. The script carries the design of the preview that the user
saw on 2026-12-13 at 16:12 UTC. It reads only files of the repository.
Run: `python3 scripts/plot_scores_synth_w8192.py`.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import plot_scores_terms as SC  # noqa: E402
import plot_w4096_weights as W  # noqa: E402

OUT = EXP / "plots" / "scores_synth_w8192.png"
SUMMARY = EXP / "results" / "timestral_synthetic8h_const_320k_summary.csv"

SYNTH_HUE = "#0d0d73"
SYNTH_RUN = "L_align, L_rep 1, no trivial positive,\nsynthetic rows only, window 8,192\nEMA fixed at 0.99995"
SYNTH_LEVEL = "Timestral synthetic8h_const at 320k\n(the same synthetic mix)"
CS_HUE = "#004400"
CS_RUN = ("20 / 0.025 / 0.025, tau 2.5, matched negatives, no representation pair,\n"
          "synthetic rows only, window 8,192\nEMA fixed at 0.99995")
CS_155 = "155k: scored with a D2Z 15k head"


def mark_155(ax, runs, column):
    """An open circle on the 155k point of the contrastive loss run: its head is D2Z 15k."""
    s = runs[-1][0]
    row = s[s.stop_k == 155]
    ax.plot(row.stop_k, row[column], color=CS_HUE, marker="o", markersize=7,
            markerfacecolor="white", markeredgewidth=1.2, linestyle="none", label=CS_155, zorder=4)


def synth_run():
    path = EXP / "results/timestral_w8192_align_rep1c_synth/scores.csv"
    s = pd.read_csv(path, dtype={"score_sha": str})
    return s[s.decode == "b4"].sort_values("stop_k"), SYNTH_RUN, SYNTH_HUE, "x"


def contrastive_synth_run():
    path = EXP / "results/timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth/scores.csv"
    s = pd.read_csv(path, dtype={"score_sha": str})
    return s[s.decode == "b4"].sort_values("stop_k"), CS_RUN, CS_HUE, "+"


def synth_level():
    summary = pd.read_csv(SUMMARY).set_index("term")
    return {(t, m): summary.loc[t, f"gm_relative_{m}"] for t, _ in SC.TERMS for m, _ in W.METRICS}


LEVEL = synth_level()
usual_limits = W.panel_limits


def limits(runs, levels, term, metric):
    """The usual y limits, widened to show the synthetic8h_const level."""
    low, top = usual_limits(runs, levels, term, metric)
    pad = (top - low) * 0.06
    return min(low, LEVEL[(term, metric)] - pad), max(top, LEVEL[(term, metric)] + pad)


W.panel_limits = limits


def main():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    runs = W.score_runs() + [synth_run(), contrastive_synth_run()]
    stops = sorted({int(k) for s, _, _, _ in runs for k in s.stop_k})
    # A tick keeps its label only when the next tick is at least 15k away (120k sits at 125k,
    # 155k at 166k).
    tick_labels = [f"{k}k" if i + 1 == len(stops) or stops[i + 1] - k >= 15 else ""
                   for i, k in enumerate(stops)]
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 8.8))
    fig.suptitle("Scores with the full context (4,096 values; the synthetic-only runs: 8,192), "
                 "by weights (contrastive / SIGReg e / SIGReg h)", x=0.01, ha="left", color=SC.INK, fontsize=12.5)
    for r, (metric, label) in enumerate(W.METRICS):
        for c, (term, term_label) in enumerate(SC.TERMS):
            ax = axes[r, c]
            W.scores_panel(ax, runs, levels, term, metric)
            mark_155(ax, runs, W.column(term, metric))
            ax.axhline(LEVEL[(term, metric)], color=SYNTH_HUE, linewidth=1.2, linestyle=(0, (5, 3)),
                       label=SYNTH_LEVEL, zorder=1)
            ax.set_xticks(stops, tick_labels, fontsize=7.5)
            ax.set_title(f"{label}, {term_label}", color=SC.INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("Training step", color=SC.INK2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    names = []
    for _, n, _, _ in runs:
        names.append(n)
        if n == W.REFERENCE:
            names.append(W.BAND)
        if n == CS_RUN:
            names.append(CS_155)
    for key, n, _ in SC.LEVELS:
        names += [n, W.BEST_BAND] if key == "best" else [n]
    names.append(SYNTH_LEVEL)
    order = [labels.index(n) for n in names]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.775, 0.95), frameon=False, fontsize=8.5, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 0.77, 0.96))
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


main()
