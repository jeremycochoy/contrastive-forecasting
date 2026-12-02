"""The loss figure of run 1 of cf#513 (timestral_query_align), from the files of results/. The score
figure is plot_scores_terms.py.

plots/run1_loss_parts.png: the weighted parts of the training loss of run 1, stacked, as the mean of
each part in log-spaced bins of steps. The weights of --loss align (train.py of code_f7afc6e3): 10 on
each of the 4 horizons of L_align, rep_w of the CSV (0.1) on L_rep, 1 on SIGReg of e and of h. The
script checks that the sum of the parts is the loss column. results/run1_loss_parts.csv holds the
values of the figure.
    python3 plot_run1.py [<losses CSV of run 1>]   (default results/run1/timestral_query_align_losses.csv.gz)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # reports/2026-12-01_timestral_backbone
RUN = "timestral_query_align"
LAST_STEP = 100_000

# The hues: the categorical palette of the dataviz skill, light mode.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# The loss parts, from the bottom of the stack to its top (adjacent pairs pass the validator).
PARTS = [  # (key, legend name, hue)
    ("align", "10 × L_align (4 horizons)", "#f47230"),
    ("sigreg_e", "SIGReg on e", "#6a4ce2"),
    ("rep", "0.1 × L_rep", "#ee7fac"),
    ("sigreg_h", "SIGReg on h", "#f2a600"),
]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def loss_parts(csv_path):
    d = pd.read_csv(csv_path)
    cols = ["step", "loss", "rep_w", "l_rep", "sigreg_e", "sigreg_h"] + [f"l_align_d{j}" for j in range(4)]
    bad = d[cols].isna().any(axis=1)
    d = d[~bad & (d.step <= LAST_STEP)]
    parts = pd.DataFrame({"step": d.step,
                          "align": 10.0 * d[[f"l_align_d{j}" for j in range(4)]].sum(axis=1),
                          "sigreg_e": d.sigreg_e, "rep": d.rep_w * d.l_rep, "sigreg_h": d.sigreg_h,
                          "loss": d.loss})
    total = parts[[k for k, _, _ in PARTS]].sum(axis=1)
    rel = ((total - parts.loss).abs() / parts.loss.abs()).max()
    print(f"{csv_path}: {len(d)} rows to step {int(d.step.max())}, {int(bad.sum())} rows with an empty value; "
          f"rep_w from {d.rep_w.min()} to {d.rep_w.max()}; largest |sum of the parts - loss| / loss: {rel:.2e}")
    if rel > 1e-4:
        sys.exit("the parts do not give the loss column: check the weights")
    edges = np.unique(np.round(np.geomspace(1, LAST_STEP + 1, 90)).astype(int))
    parts["bin"] = np.searchsorted(edges, parts.step, side="right") - 1
    g = parts.groupby("bin")
    binned = g[[k for k, _, _ in PARTS] + ["loss"]].mean()
    binned.insert(0, "step_hi", g.step.max())
    binned.insert(0, "step_lo", g.step.min())
    binned.insert(2, "rows", g.size())
    binned["step_mid"] = np.sqrt(binned.step_lo * binned.step_hi)
    return binned.reset_index(drop=True)


def plot_loss_parts(binned, path):
    fig, ax = plt.subplots(figsize=(9, 4.3))
    style(ax)
    ax.stackplot(binned.step_mid, *[binned[k] for k, _, _ in PARTS], labels=[n for _, n, _ in PARTS],
                 colors=[h for _, _, h in PARTS], edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(1, LAST_STEP)
    ax.set_xticks([1, 10, 100, 1_000, 10_000, 100_000], ["1", "10", "100", "1k", "10k", "100k"])
    ax.set_ylim(0, None)
    ax.set_xlabel("Training step (log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Weighted part of the loss", color=INK2, fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("Timestral backbone, L_align", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    losses = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "results" / "run1" / f"{RUN}_losses.csv.gz"
    (EXP / "plots").mkdir(exist_ok=True)
    binned = loss_parts(losses)
    binned.round(5).to_csv(EXP / "results" / "run1_loss_parts.csv", index=False)
    plot_loss_parts(binned, EXP / "plots" / "run1_loss_parts.png")
    last = binned.iloc[-1]
    shares = ", ".join(f"{n} {100 * last[k] / last[[p for p, _, _ in PARTS]].sum():.1f} %" for k, n, _ in PARTS)
    print(f"last bin (steps {int(last.step_lo)} to {int(last.step_hi)}): loss {last.loss:.3f}; {shares}")


if __name__ == "__main__":
    main()
