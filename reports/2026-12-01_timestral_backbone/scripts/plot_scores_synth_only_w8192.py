"""plots/scores_synth_only_w8192.png: the runs on synthetic rows only, with synthetic8h_const at each step.

Lines: our 2 runs on synthetic rows only, window 8,192, trained in latent space (L_align, and the
contrastive loss), each with its own hue and marker. Gold points: the
Timestral run synthetic8h_const (value space, the same synthetic mix) at each scored step, 10k to 485k
(results/timestral_synthetic8h_const_terms.csv). Flat dashed levels: released Timestral-5M and our best
Timestral-5M training. An open circle at 155k marks the one stop with a D2Z 15k head. The script
carries the design of the preview that the user saw on 2026-12-14 at
09:21:49 and 09:23:11 UTC. It reads only files of the repository.
Run: `python3 scripts/plot_scores_synth_only_w8192.py`.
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

OUT = EXP / "plots" / "scores_synth_only_w8192.png"
TERMS_CSV = EXP / "results" / "timestral_synthetic8h_const_terms.csv"

RUNS = [  # (scores csv folder, legend name, hue, marker)
    ("timestral_w8192_align_rep1c_synth",
     "L_align, L_rep 1, positive pair removed,\nsynthetic rows only, window 8,192, head trained on real rows\n"
     "EMA fixed at 0.99995",
     "#0d0d73", "x"),
    ("timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth",
     "20 / 0.025 / 0.025, tau 2.5, matched negatives,\nno representation pair, synthetic rows only, window 8,192,\n"
     "head trained on real rows\nEMA fixed at 0.99995",
     "#004400", "+"),
]
GOLD = "#c8960c"
GOLD_NAME = "Timestral synthetic8h_const, our rerun on the same\nsynthetic mix (value space), score at each step"
CS_HUE = RUNS[1][2]
CS_155 = "155k: scored with a D2Z 15k head"


def mark_155(ax, runs, column):
    """An open circle on the 155k point of the contrastive loss run: its head is D2Z 15k."""
    s = runs[1][0]
    row = s[s.stop_k == 155]
    ax.plot(row.stop_k, row[column], color=CS_HUE, marker="o", markersize=7,
            markerfacecolor="white", markeredgewidth=1.2, linestyle="none", label=CS_155, zorder=4)


def our_runs():
    runs = []
    for folder, name, hue, marker in RUNS:
        s = pd.read_csv(EXP / "results" / folder / "scores.csv", dtype={"score_sha": str})
        s = s[s.decode == "b4"].astype({"stop_k": int}).sort_values("stop_k")
        runs.append((s, name, hue, marker))
    return runs


def gold_scores():
    """One row for each scored step of synthetic8h_const: the step in k, then the columns of our scores.csv."""
    terms = pd.read_csv(TERMS_CSV)
    rows = []
    for stop_k, part in terms.groupby("stop_k"):
        part = part.set_index("term")
        row = {"stop_k": int(stop_k)}
        for term, _ in SC.TERMS:
            for metric, _ in W.METRICS:
                row[W.column(term, metric)] = part.loc[term, f"gm_{metric}"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("stop_k")


GOLD_ROWS = gold_scores()
usual_limits = W.panel_limits


def limits(runs, levels, term, metric):
    """The usual y limits, widened to show each gold point."""
    low, top = usual_limits(runs, levels, term, metric)
    y = GOLD_ROWS[W.column(term, metric)]
    pad = (top - low) * 0.04
    return min(low, y.min() - pad), max(top, y.max() + pad)


W.panel_limits = limits


def main():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    runs = our_runs()
    ticks = [10] + list(range(50, GOLD_ROWS.stop_k.max() + 1, 50))
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 8.8))
    fig.suptitle("Scores with the full context of 8,192 values: our width-320 runs on synthetic rows only",
                 x=0.01, ha="left", color=SC.INK, fontsize=12.5)
    for r, (metric, label) in enumerate(W.METRICS):
        for c, (term, term_label) in enumerate(SC.TERMS):
            ax = axes[r, c]
            W.scores_panel(ax, runs, levels, term, metric)
            mark_155(ax, runs, W.column(term, metric))
            ax.plot(GOLD_ROWS.stop_k, GOLD_ROWS[W.column(term, metric)], linestyle="none", marker="v",
                    markersize=5, color=GOLD, markeredgecolor="#8a6400", markeredgewidth=0.6,
                    label=GOLD_NAME, zorder=2.5)
            ax.set_xlim(0, GOLD_ROWS.stop_k.max() + 10)
            ax.set_xticks(ticks, [f"{k}k" for k in ticks], fontsize=7.5)
            ax.set_title(f"{label}, {term_label}", color=SC.INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("Training step", color=SC.INK2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    names = [n for _, n, _, _ in runs] + [CS_155, GOLD_NAME]
    for key, n, _ in SC.LEVELS:
        names += [n, W.BEST_BAND] if key == "best" else [n]
    order = [labels.index(n) for n in names]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.80, 0.95), frameon=False, fontsize=8.5, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 0.795, 0.96))
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT, "gold steps:", GOLD_ROWS.stop_k.min(), "to", GOLD_ROWS.stop_k.max(), len(GOLD_ROWS))


main()
