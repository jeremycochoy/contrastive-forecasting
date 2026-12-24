"""The scores of the forecast heads of Appendix app:heads (tab:heads, fig:heads).

Three heads on the same frozen backbone: our model with L_align at 80,000 steps (cf#513 [E+Lrep],
code f2c21236, context 32,768). Per-config GIFT-Eval results:
  residual blocks, 15,000 steps: paper/data/gift_eval/ours_v2_align_80k.csv
  residual blocks, 30,000 steps: paper/data/heads/resblock30k_80k.csv
  linear, 15,000 steps:          paper/data/heads/linear15k_80k.csv
Each GM is checked against the score file that the run wrote on elisa (paper/data/heads/score_*.txt,
4 decimals); a mismatch stops the script.
Writes paper/data/heads/scores.csv and paper/figures/heads_by_term.pdf: the GM-MASE and
GM-CRPS of the two residual-block heads by term (the linear head is in the table only), and
paper/figures/heads_gap.pdf: the change of the 30k residual-block head from the 15k one, in percent.
Usage: python3 paper/scripts/plot_heads.py
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER / "scripts"))
from ablation_scores import COLUMNS, NAIVE, TERMS, gm, read, score_file  # noqa: E402

HEADS = [  # key, label, per-config results, score file
    ("resblock15k", "Residual blocks, 15k steps", PAPER / "data/gift_eval/ours_v2_align_80k.csv",
     PAPER / "data/heads/score_resblock15k.txt"),
    ("resblock30k", "Residual blocks, 30k steps", PAPER / "data/heads/resblock30k_80k.csv",
     PAPER / "data/heads/score_resblock30k.txt"),
    ("linear15k", "Linear, 15k steps", PAPER / "data/heads/linear15k_80k.csv",
     PAPER / "data/heads/score_linear15k.txt"),
]
COLOURS = {"resblock15k": "#257de0", "resblock30k": "#E69F00", "linear15k": "#8c8c8c"}
MARKERS = {"resblock15k": "o", "resblock30k": "s", "linear15k": "^"}
INK, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.edgecolor": INK, "axes.labelcolor": INK})


def main():
    naive = read(NAIVE)
    rows = []
    for key, label, path, check in HEADS:
        results = read(path)
        if set(results) != set(naive):
            sys.exit(f"{path}: {len(results)} configurations, the seasonal naive has {len(naive)}")
        logs = {m: {c: math.log(float(results[c][col]) / float(naive[c][col])) for c in naive}
                for m, col in COLUMNS.items()}
        line = dict(key=key, label=label)
        for m in COLUMNS:
            line[f"gm_{m}"] = gm(list(logs[m].values()))
        for m in COLUMNS:
            for term in TERMS:
                line[f"{m}_{term}"] = gm([v for c, v in logs[m].items() if c.split("/")[-1] == term])
        for name, value in score_file(check).items():
            if abs(line[name] - value) > 6e-5:
                sys.exit(f"{key} {name}: {line[name]:.5f} here, {value} in {check.name}")
        rows.append(line)
    out = PAPER / "data" / "heads" / "scores.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

    # The two residual-block heads by term, GM-MASE and GM-CRPS. The linear head is in tab:heads only:
    # on the same axis it would hide the small gap between the two residual-block heads.
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    x = range(len(TERMS))
    for a, (m, name) in zip(axes, (("mase", "GM-MASE"), ("crps", "GM-CRPS"))):
        for r in rows[:2]:
            a.plot(x, [r[f"{m}_{t}"] for t in TERMS], color=COLOURS[r["key"]], marker=MARKERS[r["key"]],
                   lw=1.3, ms=4.5, label=r["label"])
        a.set_xticks(list(x), [f"{t} term" for t in TERMS])
        a.set_xlim(-0.3, len(TERMS) - 0.7)
        a.set_ylabel(f"{name} (lower is better)")
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(colors=INK, labelsize=7)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "heads_by_term.pdf")
    plt.close(fig)

    # The 30k residual-block head against the 15k one, in percent, by term.
    fig, bx = plt.subplots(figsize=(4.0, 2.4))
    base, other = rows[0], rows[1]
    width = 0.36
    for k, (m, name, hatch) in enumerate((("mase", "GM-MASE", None), ("crps", "GM-CRPS", "///"))):
        gaps = [100 * (other[f"{m}_{t}"] / base[f"{m}_{t}"] - 1) for t in TERMS]
        xs = [v + (k - 0.5) * width for v in x]
        bx.bar(xs, gaps, width, color=COLOURS["resblock30k"], hatch=hatch, edgecolor="white", lw=0.5, label=name)
        for xv, g in zip(xs, gaps):
            bx.text(xv, g + (0.05 if g >= 0 else -0.05), f"{g:+.1f}", ha="center",
                    va="bottom" if g >= 0 else "top", fontsize=6)
    bx.axhline(0.0, color=INK, lw=0.8)
    bx.set_xticks(list(x), [f"{t} term" for t in TERMS])
    bx.set_ylim(-1.5, 1.5)
    bx.set_ylabel("change from 15k steps (%)")
    bx.grid(axis="y", color=GRID, lw=0.6)
    bx.set_axisbelow(True)
    bx.tick_params(colors=INK, labelsize=7)
    bx.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "heads_gap.pdf")
    plt.close(fig)
    for r in rows:
        print(f"{r['key']:12s} " + " ".join(f"{k} {r[k]:.4f}" for k in r if k.startswith(("gm_", "mase_", "crps_"))))
    print("each head checked against its score file; wrote", out.relative_to(PAPER), "and figures/heads_by_term.pdf")


if __name__ == "__main__":
    main()
