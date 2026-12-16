"""The change over time of each weighted part of the training loss, for the tau 2.5 runs.

    python3 plot_loss_changes.py   # from reports/2026-12-01_timestral_backbone/scripts/

Each part: the forecast pair gap, the representation pair gap, the negatives part, 0.025 x SIGReg on e
and 0.25 x SIGReg on h. The negatives part is gap_negatives when the CSV logs it. This gap is the
negatives term minus the logged floor, so the total of that column leaves out weight x l_floor. Else it
is l_joint minus the 2 gaps, which includes l_floor, and l_floor changes with the negative count of each
batch. The 3 contrastive parts are multiplied by the weight of the contrastive loss of the run. Steps
with no mixup, bins of 2,500 steps, no partial last bin. Row 1: the change since the bin 2,500-5,000
(above 0: the part grew). Row 2: the rate, per 10,000 steps, over 3 bins (above 0: the part rises at that
time). One column for each tau 2.5 run with a losses file in results/, each with its own legend: the
negatives part and the total of a column with gap_negatives leave out the floor ("negatives part above the
floor", "total without 20 x floor"). 2 lines under each legend define the floor and the pair gap.
Writes plots/loss_changes.png and
results/loss_changes.txt (the bin means at the bins 2,500-5,000, 47,500-50,000 and 97,500-100,000, and
the changes between them, with "-" for a bin that the run does not reach yet).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # reports/2026-12-01_timestral_backbone
RES = EXP / "results"
sys.path.insert(0, str(HERE))
import plot_loss_parts as LP  # noqa: E402

BIN = 2_500
TXT_BINS = (1, 19, 39)                               # 2,500-5,000, 47,500-50,000, 97,500-100,000
RUNS = (("timestral_w4096_tau25_cw1", 1, "1 / 0.025 / 0.25, tau 2.5, EMA ramp 0.99995 to 1"),
        ("timestral_w4096_tau25_cw20", 20, "20 / 0.025 / 0.25, tau 2.5, EMA ramp 0.99995 to 1"))
PARTS = (("forecast", "forecast pair gap", "#e8590c", "o"),
         ("representation", "representation pair gap", "#6a4ce2", "s"),
         ("negatives", "negatives part", "#c2409c", "D"),
         ("sigreg_e", "0.025 × SIGReg on e", "#1a8fc8", "^"),
         ("sigreg_h", "0.25 × SIGReg on h", "#2f9e5e", "v"))
COLS = [p for p, _, _, _ in PARTS] + ["total"]
# 2 lines under each legend: the 2 terms of its names. loss.py lines 203 to 206 at 151f228f (the code of the
# weight-20 run, results/timestral_w4096_tau25_cw20/run.env): l_floor and the gaps of the fraction.
TERMS = ("floor: the contrastive loss with each positive pair at cosine 1 and each negative at cosine 0\n"
         "pair gap: the part of the contrastive loss from the difference between 1 and the cosine of the pair")


def legend_names(weight, above_floor):
    """{part: legend name} of one column: the negatives part and the total name the floor."""
    names = {p: name for p, name, _, _ in PARTS}
    if above_floor:  # gap_negatives: the negatives term minus the logged floor
        names.update(negatives="negatives part above the floor", total=f"total without {weight:g} × floor")
    else:            # l_joint minus the 2 gaps: the floor stays in
        names.update(negatives="negatives part, with the floor", total="total")
    return names


def parts(run, weight):
    """The bin means of each weighted part, from the bin 2,500-5,000 on (the joined losses files), and True
    when the negatives part is gap_negatives (above the floor)."""
    d = LP.read_run(RES / run, run)
    last = int(d.step.max())                          # the last logged step of the run
    d = d[d.mixup_applied == 0]
    above_floor = "gap_negatives" in d
    negatives = d.gap_negatives if above_floor else d.l_joint - d.gap_forecast - d.gap_latent
    d = d.assign(forecast=weight * d.gap_forecast, representation=weight * d.gap_latent,
                 negatives=weight * negatives, sigreg_e=0.025 * d.sigreg_e, sigreg_h=0.25 * d.sigreg_h)
    d["total"] = d[[p for p, _, _, _ in PARTS]].sum(axis=1)
    d["bin"] = d.step // BIN
    g = d.groupby("bin")
    b = g[COLS].mean()
    full = (b.index + 1) * BIN - 1 <= last           # the run reached the last step of the bin
    return b[(b.index >= 1) & full], above_floor      # no partial last bin


def panel(ax, x, series, title, ylabel, xmax, names):
    for (p, _, hue, marker) in PARTS:
        ax.plot(x, series[p], color=hue, marker=marker, markersize=3.5, markevery=4 if len(x) > 12 else 1,
                linewidth=1.8, label=names[p])
    ax.plot(x, series["total"], color=LP.INK, linestyle="--", linewidth=1.6, label=names["total"])
    ax.axhline(0, color=LP.INK2, linewidth=1)
    ax.set_title(title, loc="left", color=LP.INK, fontsize=10.5)
    ax.set_ylabel(ylabel, color=LP.INK2, fontsize=9)
    ax.grid(color="#e6e6e3", linewidth=0.8)
    ax.tick_params(colors=LP.INK2, labelsize=8.5)
    ticks = np.arange(0, xmax + 1, 25_000)
    ax.set_xticks(ticks, ["0"] + [f"{t // 1000}k" for t in ticks[1:]])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def text_block(run, b):
    """The bin means at the bins of TXT_BINS, and the changes between them. "-": a bin not reached."""
    bins = list(TXT_BINS)
    span = {i: f"{i * BIN:,}-{(i + 1) * BIN:,}" for i in bins}
    lines = [run]
    head = "part".ljust(29) + "".join(span[i].rjust(17) for i in bins)
    head += "".join(f"{span[a]} to {span[b_]}".rjust(32) for a, b_ in zip(bins, bins[1:]))
    lines.append(head)
    for p, name, _, _ in PARTS + (("total", "total (the sum of the parts)", "", ""),):
        row = name.ljust(29)
        row += "".join(f"{b.loc[i, p]:17.4f}" if i in b.index else "-".rjust(17) for i in bins)
        row += "".join(f"{b.loc[j, p] - b.loc[i, p]:+32.4f}" if i in b.index and j in b.index else "-".rjust(32)
                       for i, j in zip(bins, bins[1:]))
        lines.append(row)
    return "\n".join(lines)


def main():
    runs = [r for r in RUNS if (RES / r[0] / f"{r[0]}_losses.csv.gz").exists()]
    data = [(run, weight, label, *parts(run, weight)) for run, weight, label in runs]
    xmax = max((int(b.index.max()) + 1) * BIN for _, _, _, b, _ in data)  # the end of the last full bin
    fig, axes = plt.subplots(2, len(data), figsize=(7.4 * len(data), 8.8), sharex=True, squeeze=False)
    blocks = ["# The bin means of each weighted part of the training loss, on the steps with no mixup\n"
              "# (plot_loss_changes.py). Bins of 2,500 steps. The 3 contrastive parts are multiplied by\n"
              "# the weight of the contrastive loss of the run."]
    legends = []
    for c, (run, weight, label, b, above_floor) in enumerate(data):
        x = ((b.index + 0.5) * BIN).to_numpy()
        change = b - b.iloc[0]
        rate = (b.shift(-1) - b.shift(1)) / (2 * BIN) * 10_000
        names = legend_names(weight, above_floor)
        panel(axes[0, c], x, change, f"{label}: change since steps 2.5k-5k", "Change of the weighted part", xmax,
              names)
        panel(axes[1, c], x, rate, f"{label}: rate", "Change per 10,000 steps", xmax, names)
        axes[1, c].set_xlabel("Training step", color=LP.INK2, fontsize=9)
        axes[0, c].set_xlim(0, xmax + 1_000)
        blocks.append(text_block(run, b))
        # One legend for each column, above it: the negatives part and the total of the 2 columns differ.
        handles, labels = axes[0, c].get_legend_handles_labels()
        legends.append(fig.legend(handles, labels, ncol=3, frameon=False, fontsize=9, labelcolor=LP.INK,
                                  loc="upper left", bbox_to_anchor=(0.005 + c / len(data), 0.955)))
    # The steps, the bins and the negatives part of each run: the caption of the figure in details.json.
    fig.suptitle("Weighted parts of the training loss: change since steps 2.5k to 5k (top), "
                 "change per 10,000 steps (bottom)", x=0.01, y=0.99, ha="left", va="top", color=LP.INK,
                 fontsize=12)
    fig.canvas.draw()
    bottom = 1.0
    for legend in legends:  # the 2 terms under each legend. The panels start below them.
        box = legend.get_window_extent().transformed(fig.transFigure.inverted())
        terms = fig.text(box.x0 + 0.004, box.y0 - 0.004, TERMS, ha="left", va="top", fontsize=8.8, color=LP.INK2)
        fig.canvas.draw()
        bottom = min(bottom, terms.get_window_extent().transformed(fig.transFigure.inverted()).y0)
    fig.tight_layout(rect=(0, 0, 1, bottom + 0.02))  # the pad of tight_layout keeps the titles below the terms
    fig.savefig(EXP / "plots" / "loss_changes.png", dpi=150)
    (RES / "loss_changes.txt").write_text("\n\n".join(blocks) + "\n")


if __name__ == "__main__":
    main()
