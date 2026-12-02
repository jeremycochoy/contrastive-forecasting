"""The figures of run 1 of cf#513 (timestral_query_align), from the files of results/.

1. plots/run1_scores.png: GM-MASE and GM-CRPS at each stop, one panel for each metric. Run 1 with
   the advance decode and with B4 (results/scores.csv, score code f1038995), dark green (the mean
   of the 2 seeds, and each seed), tau 0.3, "No DropKey" and "No time-scale embedding" (the #486
   resblock head, reports/2026-11-28_reconstruction_head/results/step4_scores.csv, stops 10k to
   100k only).
2. plots/run1_loss_parts.png: the weighted parts of the training loss of run 1, stacked, as the
   mean of each part in log-spaced bins of steps. The weights of --loss align (train.py of
   code_f7afc6e3): 10 on each of the 4 horizons of L_align, rep_w of the CSV (0.1) on L_rep, 1 on
   SIGReg of e and of h. The script checks that the sum of the parts is the loss column.
   results/run1_loss_parts.csv holds the values of the figure.

Each line keeps one hue in each figure. Orange and magenta stay free for run 2.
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
REF_CSV = EXP.parent / "2026-11-28_reconstruction_head" / "results" / "step4_scores.csv"
RUN, SHA = "timestral_query_align", "f1038995"
STOPS = [10, 25, 50, 75, 100]
LAST_STEP = 100_000

# The hues: the categorical palette of the dataviz skill, light mode. The 4 references pass the
# all-pairs checks of its validator; blue and red (run 1) pass against each other. Violet sits
# near blue for CVD, thus it marks a reference, away from the run 1 lines. The markers are the
# second encoding.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINES = [  # (key, legend name, hue, marker)
    ("advance", "Run 1, advance", "#257de0", "o"),
    ("b4", "Run 1, B4", "#ec4647", "s"),
    ("green", "Dark green", "#008a17", "D"),
    ("tau", "Tau 0.3", "#6a4ce2", "^"),
    ("nodk", "No DropKey", "#f2a600", "v"),
    ("notse", "No time-scale embedding", "#00b894", "P"),
]
REF_SERIES = {"seed1": "Reference, seed 1", "seed2": "Reference, seed 2",
              "tau": "Joint loss, tau 0.3 (6+6, width 320)", "nodk": "No DropKey",
              "notse": "No time-scale embedding"}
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


def score_lines():
    """{key: {metric: [value at each stop]}}, and the 2 seeds of dark green."""
    run = pd.read_csv(EXP / "results" / "scores.csv")
    run = run[(run.run == RUN) & (run.score_sha == SHA)]
    refs = pd.read_csv(REF_CSV)
    refs = refs[refs.stop_k.isin(STOPS)]
    out, seeds = {}, {}
    for key, decode in (("advance", "advance"), ("b4", "b4")):
        r = run[run.decode == decode].set_index("stop_k")
        out[key] = {m: [r[m].get(k, np.nan) for k in STOPS] for m in ("gm_mase", "gm_crps")}
    for key, series in REF_SERIES.items():
        r = refs[refs.series == series].set_index("stop_k")
        vals = {m: [r[m].get(k, np.nan) for k in STOPS] for m in ("gm_mase", "gm_crps")}
        (seeds if key.startswith("seed") else out)[key] = vals
    out["green"] = {m: list((np.array(seeds["seed1"][m]) + np.array(seeds["seed2"][m])) / 2)
                    for m in ("gm_mase", "gm_crps")}
    return out, seeds


def plot_scores(path):
    lines, seeds = score_lines()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
    for ax, (metric, title) in zip(axes, (("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS"))):
        style(ax)
        for key, name, hue, marker in LINES:
            y = np.array(lines[key][metric], dtype=float)
            ok = np.isfinite(y)
            ax.plot(np.array(STOPS)[ok], y[ok], color=hue, marker=marker, markersize=6, linewidth=1.6,
                    label=name, zorder=3)
        s1, s2 = (np.array(seeds[s][metric], dtype=float) for s in ("seed1", "seed2"))
        for x, a, b in zip(STOPS, s1, s2):
            ax.plot([x, x], [a, b], color="#008a17", linewidth=0.9, zorder=2)
        ax.plot(STOPS + STOPS, list(s1) + list(s2), linestyle="none", marker="D", markersize=4.5,
                markerfacecolor="white", markeredgecolor="#008a17", markeredgewidth=1.1,
                label="Dark green, each seed", zorder=2)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xticks(STOPS, [f"{k}k" for k in STOPS])
        ax.set_xlabel("Training step", color=INK2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in ("Run 1, advance", "Run 1, B4", "Dark green", "Dark green, each seed",
                                      "Tau 0.3", "No DropKey", "No time-scale embedding")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="center right", frameon=False,
               fontsize=9, labelcolor=INK)
    fig.suptitle("Run 1 against the references (lower is better)", color=INK, fontsize=12, x=0.02,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    ax.set_title("Run 1: the weighted parts of the training loss", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    losses = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "results" / "run1" / f"{RUN}_losses.csv.gz"
    (EXP / "plots").mkdir(exist_ok=True)
    plot_scores(EXP / "plots" / "run1_scores.png")
    binned = loss_parts(losses)
    binned.round(5).to_csv(EXP / "results" / "run1_loss_parts.csv", index=False)
    plot_loss_parts(binned, EXP / "plots" / "run1_loss_parts.png")
    last = binned.iloc[-1]
    shares = ", ".join(f"{n} {100 * last[k] / last[[p for p, _, _ in PARTS]].sum():.1f} %" for k, n, _ in PARTS)
    print(f"last bin (steps {int(last.step_lo)} to {int(last.step_hi)}): loss {last.loss:.3f}; {shares}")


if __name__ == "__main__":
    main()
