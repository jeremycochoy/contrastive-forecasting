"""The GM-MASE and the GM-CRPS of our two 6+6-layer models and the Moirai copy against the
training steps (#482), from results/gm_crps.csv (scripts/gm_crps.py).

Left: GM-MASE. Right: GM-CRPS (GM-Relative CRPS over the 97 GIFT-Eval configurations). Lower
is better; the dotted line in the MASE panel is the seasonal naive (1). Log scale of steps.

Output: paper/figures/gm_curves_6p6.png.
Usage: python3 plot_gm_curves.py [--table <gm_crps.csv>] [--out <png>]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
# (series of gm_crps.csv, label, colour, line style); the second reference is seed 2
SERIES = [("Reference, seed 1", "Ours, 6+6 layers, width 320 (dark green), seed 1", "#1b7837", "-"),
          ("Reference, seed 2", "Ours, 6+6 layers, width 320 (dark green), seed 2", "#1b7837", "--"),
          ("Joint loss, tau 0.3 (6+6, width 320)", "Ours, joint loss, τ = 0.3, 6+6 layers, width 320",
           "#7fbf7b", "-"),
          ("Moirai copy, width 384", "Moirai-style, width 384", "#d55e00", "-")]
PANELS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
TICKS = [10, 25, 50, 75, 100, 125, 166]
INK, GRID = "#191919", "#e6e6e6"


def read(path):
    """{(series, stop in k): row}."""
    with open(path) as f:
        return {(r["series"], int(r["stop_k"])): r for r in csv.DictReader(f)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", type=Path, default=HERE.parent / "results" / "gm_crps.csv")
    p.add_argument("--out", type=Path, default=REPO / "paper" / "figures" / "gm_curves_6p6.png")
    a = p.parse_args(argv)
    rows = read(a.table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (key, name) in zip(axes, PANELS):
        for series, label, colour, dash in SERIES:
            points = sorted((k, float(r[key])) for (s, k), r in rows.items() if s == series)
            if points:
                ax.plot(*zip(*points), color=colour, ls=dash, lw=2, marker="o", ms=5,
                        mfc="white" if dash == "--" else colour, label=label)
        if key == "gm_mase":  # in CRPS the naive (1) would flatten the curves (0.65 to 0.75)
            ax.axhline(1.0, color="#8c8c8c", ls=":", lw=1.2, label="seasonal naive")
        ax.set_xscale("log")
        ax.set_xticks(TICKS, [str(t) for t in TICKS])
        ax.minorticks_off()
        ax.set_xlabel("steps (thousands, log scale)", color=INK)
        ax.set_ylabel(name, color=INK)
        ax.set_title(f"{name} of each model against the steps", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
