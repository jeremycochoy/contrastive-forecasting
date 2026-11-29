"""The GM-MASE and the GM-CRPS of dark green trained on the data of the Timestral composite run
(#489) at each stop, against the two dark green trainings, from results/scores.csv
(score_table.py).

Blue: the run of #489. Green: the two dark green trainings (the dashed line is seed 2). The thin
dotted lines are the cooldowns, each one from the 125k score of its training. The gray band is the
mean of the two dark green trainings, plus and minus the noise of one training (their largest gap
at a stop from 50k on, #482). Lower is better.

Output: plots/scores.png.
Usage: python3 plot_scores.py [--table <scores.csv>] [--out <report folder>]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_table_script():
    spec = importlib.util.spec_from_file_location("score_table_489", HERE / "score_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ST = load_table_script()
GREEN, BLUE, INK, MUTED, GRID, BAND = ("#1b7837", "#257de0", "#191919", "#5f5f5f", "#e6e6e6",
                                       "#9a9a9a")
START = 125             # the save (thousands of steps) that each cooldown starts from
# {series: (hue, line style, width, marker, filled marker)}
STYLE = {"Dark green, seed 1": (GREEN, "-", 2.0, "o", True),
         "Dark green, seed 2": (GREEN, "--", 2.0, "o", False),
         "Dark green, cooldown 1": (GREEN, ":", 1.4, "^", True),
         "Dark green, cooldown 2": (GREEN, ":", 1.4, "^", False),
         "Timestral data": (BLUE, "-", 2.6, "o", True),
         "Timestral data, cooldown": (BLUE, ":", 1.6, "^", True)}
TRAINING_OF = {"Dark green, cooldown 1": "Dark green, seed 1",
               "Dark green, cooldown 2": "Dark green, seed 1",
               "Timestral data, cooldown": "Timestral data"}


def read(path):
    with open(path) as f:
        return [dict(r, stop_k=int(r["stop_k"]), gm_mase=float(r["gm_mase"]),
                     gm_crps=float(r["gm_crps"])) for r in csv.DictReader(f)]


def curves(lines, metric):
    """{series: {stop: value}}. A cooldown starts at the 125k score of its training."""
    out = {}
    for series in STYLE:
        points = ST.values(lines, series, metric)
        start = ST.values(lines, TRAINING_OF.get(series, series), metric).get(START)
        if points and series in TRAINING_OF and start is not None:
            points = {START: start, **points}
        out[series] = dict(sorted(points.items()))
    return out


def band_label(lines):
    sizes = ", ".join(f"{ST.noise(lines, metric):.4f} {name}" for metric, name in ST.METRICS)
    return f"mean of the 2 dark green trainings ± the noise of one training ({sizes})"


def draw_band(ax, lines, metric):
    """The mean of the 2 dark green trainings, plus and minus the noise of one training."""
    one, two = (ST.values(lines, f"Dark green, seed {i}", metric) for i in (1, 2))
    noise, stops = ST.noise(lines, metric), sorted(set(one) & set(two))
    mean = [(one[k] + two[k]) / 2 for k in stops]
    ax.fill_between(stops, [m - noise for m in mean], [m + noise for m in mean], color=BAND,
                    alpha=0.18, lw=0, zorder=0, label=band_label(lines))


def draw_panel(ax, lines, metric, name):
    draw_band(ax, lines, metric)
    for series, points in curves(lines, metric).items():
        if not points:
            continue
        hue, dash, width, marker, filled = STYLE[series]
        # A cooldown has no marker at its start: the marker of its training is there.
        ax.plot(*zip(*points.items()), color=hue, ls=dash, lw=width, marker=marker, ms=7,
                mfc=hue if filled else "white", mec=hue if not filled else "white", mew=1.4,
                markevery=slice(1 if series in TRAINING_OF and START in points else 0, None),
                label=series, zorder=3 if hue == BLUE else 2)
    ax.set_xticks([10, 25, 50, 75, 100, 125, 150, 166])
    ax.set_xlabel("training steps (thousands)", color=INK)
    ax.set_ylabel(f"{name} (lower is better)", color=INK)
    ax.set_title(f"{name} at each stop", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", type=Path, default=HERE.parent / "results" / "scores.csv")
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    a = p.parse_args(argv)
    lines = read(a.table)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (metric, name) in zip(axes, ST.METRICS):
        draw_panel(ax, lines, metric, name)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:1], labels[:1], loc="lower center", frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.legend(handles[1:], labels[1:], loc="lower center", ncol=6, frameon=False, fontsize=9,
               handlelength=3.6, bbox_to_anchor=(0.5, 0.045))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = a.out / "plots" / "scores.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
