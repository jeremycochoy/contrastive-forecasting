"""Each ablation against the reference (#482), at 166k steps and at the best checkpoint of its run.

Left panel: the score of each run at 166k steps. Right panel: its score at its best checkpoint (the
stop with its lowest GM-MASE). The grey dots are the two trainings of the reference, the grey line
is their mean, and the grey band is this mean plus and minus the noise of one training
(verdict_table.py). Beside each panel: the certainty that the change is worse (best_checkpoint.py),
in bold for a row outside the band, and the stop of the best checkpoint. The line of the reference
gives the certainty that seed 2 is worse than seed 1.

Inputs: results/best_checkpoint.csv (best_checkpoint.py) and results/verdict_table.csv.
Outputs: plots/ablation_gm_mase_166k_best.png and plots/ablation_gm_crps_166k_best.png.
Usage: python3 plot_comparison.py [--out <report folder>]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
REF_Y, PART_GAP = -2.0, 1.0  # the line of the two references, and the space above a part for its name
PANELS = [("166k", "At 166k steps"), ("best", "At the best checkpoint (lowest GM-MASE)")]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_482", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABL, BEST = load_script("plot_ablations"), load_script("best_checkpoint")
INK, REF_HUE, ROW_HUE, GRID, LABELS = ABL.INK, ABL.REF_HUE, ABL.ROW_HUE, ABL.GRID, ABL.LABELS
PARTS = {row[0]: row[2] for row in ABL.load_rows().ROWS}


def read(out, metric):
    """(the lines of the two references, {row: line}, the noise of one training) of one metric."""
    def lines(name):
        with open(out / "results" / name) as f:
            return [r for r in csv.DictReader(f) if r["metric"] == metric]
    scores = lines("best_checkpoint.csv")
    return ([r for r in scores if not r["row"]], {int(r["row"]): r for r in scores if r["row"]},
            float(lines("verdict_table.csv")[0]["noise"]))


def positions(rows):
    """The y of each row: one gap between two parts."""
    ys, y, last = {}, 0.0, None
    for row in rows:
        y += PART_GAP if last not in (None, PARTS[row]) else 0.0
        ys[row], y, last = y, y + 1.0, PARTS[row]
    return ys


def column(ax, x, header, texts):
    """One column of texts [(y, text, weight)] beside a panel, with its header."""
    ax.text(x, 1.01, header, transform=ax.transAxes, color=INK, fontsize=9, ha="center", va="bottom")
    for y, text, weight in texts:
        ax.text(x, y, text, transform=ax.get_yaxis_transform(), color=INK, fontsize=9.5, ha="center",
                va="center", fontweight=weight)


def draw_references(ax, refs, noise):
    """The two references, their mean and the noise band. Returns the mean."""
    mean = sum(refs) / len(refs)
    ax.axvspan(mean - noise, mean + noise, color=REF_HUE, alpha=0.2, lw=0, zorder=0)
    ax.axvline(mean, color=REF_HUE, lw=1.6, zorder=1)
    ax.plot(refs[0], REF_Y, "o", color=REF_HUE, ms=5.5, zorder=4)
    ax.plot(refs[1], REF_Y, "o", mfc="none", mec=REF_HUE, mew=1.6, ms=9.5, zorder=3)
    return mean


def panel(ax, place, references, rows, ys, noise):
    """The panel of one place ("166k" or "best"): a dot per row with a line from the mean, its certainty."""
    mean = draw_references(ax, [float(r[f"at_{place}"]) for r in references], noise)
    texts = [(REF_Y, "seed 2: " + BEST.percent(references[1][f"certainty_{place}"]), "normal")]
    for row, line in rows.items():
        value, y = float(line[f"at_{place}"]), ys[row]
        ax.plot([mean, value], [y, y], color=ROW_HUE, lw=2, zorder=2)
        ax.plot(value, y, "o", color=ROW_HUE, ms=8, mec="white", mew=1.5, zorder=5)
        weight = "bold" if abs(value - mean) > noise else "normal"
        texts.append((y, BEST.percent(line[f"certainty_{place}"]), weight))
    column(ax, 1.1, "certainty\nit is worse", texts)
    if place == "best":
        stops = [(ys[row], f"{line['best_stop_k']}k", "normal") for row, line in rows.items()]
        both = ", ".join(f"{r['best_stop_k']}k" for r in references)
        column(ax, 1.34, "best\ncheckpoint", stops + [(REF_Y, both, "normal")])


def style(ax, title, name, ys):
    ax.set_title(title, color=INK, fontsize=11.5)
    ax.set_xlabel(f"{name} (lower is better)", color=INK)
    ax.set_yticks([REF_Y, *ys.values()], ["Reference, seeds 1 and 2"] + [LABELS[row] for row in ys])
    ax.set_ylim(max(ys.values()) + 0.7, REF_Y - 0.7)
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def part_names(ax, ys):
    """The name of each part of the table, above its first row."""
    for part in dict.fromkeys(PARTS[row] for row in ys):
        first = min(ys[row] for row in ys if PARTS[row] == part)
        ax.text(-0.015, first - 0.85, part, transform=ax.get_yaxis_transform(), color=INK, fontsize=9.5,
                fontweight="bold", ha="right", va="center")


def legend(fig, noise):
    """The marks, the band and the definition of the certainty, in three lines under the panels."""
    dot = dict(ls="", marker="o", color=REF_HUE)
    place = dict(loc="lower center", frameon=False, fontsize=9.5)
    fig.legend(handles=[
        Line2D([], [], label="reference, seed 1", ms=5.5, **dot),
        Line2D([], [], label="reference, seed 2", ms=9.5, mfc="none", mew=1.6, **dot),
        Line2D([], [], label="mean of the two references", color=REF_HUE, lw=1.6),
        Line2D([], [], label="ablation (bold certainty: outside the band)", ls="", marker="o", color=ROW_HUE,
               ms=8)], ncol=4, bbox_to_anchor=(0.5, 0.062), **place)
    fig.legend(handles=[Patch(facecolor=REF_HUE, alpha=0.2, label="± noise of one training: the largest gap between "
                              f"the two references at the same step, from 50k steps on ({noise:.4f})")],
               bbox_to_anchor=(0.5, 0.033), **place)
    fig.text(0.5, 0.016, f"certainty: the share of {BEST.DRAWS:,} random draws of the 23 GIFT-Eval datasets, with "
             "replacement, in which the score is above the mean of the two references (for seed 2: above seed 1)",
             color=INK, fontsize=9.5, ha="center", va="center")


def draw(out, metric, name):
    references, rows, noise = read(out, metric)
    ys = positions(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.9), sharex=True, sharey=True)
    for ax, (place, title) in zip(axes, PANELS):
        panel(ax, place, references, rows, ys, noise)
        style(ax, title, name, ys)
    part_names(axes[0], ys)
    legend(fig, noise)
    fig.suptitle(f"{name} of each ablation against the reference", color=INK, fontsize=13, y=0.975)
    fig.subplots_adjust(left=0.17, right=0.855, top=0.88, bottom=0.175, wspace=0.3)
    fig.savefig(out / "plots" / f"ablation_{metric}_166k_best.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    (a.out / "plots").mkdir(parents=True, exist_ok=True)
    for metric, name in (("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")):
        draw(a.out, metric, name)
    print(f"wrote the two figures of {a.out / 'plots'}")


if __name__ == "__main__":
    main()
