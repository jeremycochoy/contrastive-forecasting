"""Plot the training loss of each head of the search of #486 against its
GM-MASE, with the Pearson and the Spearman correlations.

Reads results/search_scores.csv (compile_search.py). The training loss is
train_loss: the mean loss on f^(0) of the last 1,000 steps. One dot for each
head, in 3 groups: the heads with dropout, the heads with rolled latents, and
the other heads. The correlations are over all heads of the search, then over
the heads with no dropout: a head with dropout has its loss with the dropout
on. The attention head is a star and is in no correlation: it is a
transformer, and its loss has dropout 0.1.

Usage:  python3 plot_loss_vs_score.py [--scores <csv>] [--out <png>]
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_jobs import SEARCH  # noqa: E402
from plot_search_losses import ATTENTION  # noqa: E402

SCORES = HERE.parent / "results" / "search_scores.csv"
OUT = HERE.parent / "plots" / "loss_vs_score.png"
GROUPS = {"no dropout, no rolled latents": "#257de0",
          "dropout 0.1": "#f47230", "rolled latents": "#00b894"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def group(variation):
    """The group of a head of the search, from the parts of its name."""
    drop, depth = SEARCH.fullmatch(variation).groups()[4:6]
    if drop:
        return "dropout 0.1"
    return "rolled latents" if depth else "no dropout, no rolled latents"


def correlations(heads):
    """The text of the Pearson and the Spearman correlation of the heads."""
    x = [h["train_loss"] for h in heads]
    y = [h["gm_mase"] for h in heads]
    return (f"Pearson r = {pearsonr(x, y)[0]:+.2f}, "
            f"Spearman ρ = {spearmanr(x, y)[0]:+.2f}")


def read_heads(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    heads = [{"group": None if r["variation"] == ATTENTION
              else group(r["variation"]),
              "train_loss": float(r["train_loss"]),
              "gm_mase": float(r["gm_mase"])} for r in rows]
    return ([h for h in heads if h["group"]],
            next(h for h in heads if not h["group"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", default=str(SCORES))
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args(argv)
    heads, attention = read_heads(a.scores)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for name, color in GROUPS.items():
        dots = [h for h in heads if h["group"] == name]
        ax.plot([h["train_loss"] for h in dots], [h["gm_mase"] for h in dots],
                "o", ms=8, color=color, mec="white", mew=0.8,
                label=f"{name} ({len(dots)} heads)")
    ax.plot([attention["train_loss"]], [attention["gm_mase"]], "*", ms=16,
            color=INK, mec="white", mew=0.8, zorder=6,
            label="attention head (its loss has dropout 0.1)")
    plain = [h for h in heads if h["group"] != "dropout 0.1"]
    ax.text(0.02, 0.98, f"{len(heads)} heads: {correlations(heads)}\n"
            f"{len(plain)} heads with no dropout: {correlations(plain)}",
            transform=ax.transAxes, va="top", fontsize=9.5, color=INK)
    ax.set_title("Training loss against GM-MASE", loc="left", fontsize=11,
                 color=INK)
    ax.set_xlabel("training loss on f^(0), mean of the last 1,000 steps "
                  "(lower is better)", color=MUTED)
    ax.set_ylabel("GM-MASE over the 97 configs (lower is better)",
                  color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
