"""The step-4 curves of #486: GM-MASE and GM-CRPS against the backbone steps.

Inputs: results/step4_scores.csv (collect_step4.py: the selected head) and
results/gm_crps.csv of #482 (the attention head: the same runs, the same
stops). Outputs, in plots/ of the report folder:
  step4_reference_curves.png  the two reference trainings (seed 1 and seed 2)
                              with the selected head and with the attention
                              head.
                              Left GM-MASE, right GM-CRPS.
  step4_ablation_gm_mase_steps.png, step4_ablation_gm_crps_steps.png
                              each other run of step4_scores.csv (the
                              ablations, the joint loss at tau 0.3) against
                              the two references, all with the selected head.
                              The
                              style of ablation_gm_mase_steps.png of #482
                              (plot_ablations.py). The script draws them when
                              one of these runs has a score.
Lower is better. Log scale of steps.

Usage: python3 plot_step4.py [--scores <csv>] [--attention <gm_crps.csv>]
           [--out <report folder>]
"""
import argparse
import csv
import importlib.util
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
ABLATIONS = REPO / "reports" / "2026-11-27_paper_ablations"
SEED1, SEED2 = "Reference, seed 1", "Reference, seed 2"
TAU03 = "g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k"
METRICS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
# One hue for each training (a validated pair: blue and vermillion)
SEED_HUES = {SEED1: "#257de0", SEED2: "#d55e00"}
# One line style for each head: solid for the selected head, dashed for the attention head
HEADS = [("selected head", "-"), ("attention head", "--")]
TICKS = [10, 25, 50, 75, 100, 125, 150, 166]


def plot_ablations():
    """plot_ablations.py of #482: its labels, hues and axis style."""
    path = ABLATIONS / "scripts" / "plot_ablations.py"
    spec = importlib.util.spec_from_file_location("plot_ablations_482", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABL = plot_ablations()
INK, REF_HUE, ROW_HUE, style = ABL.INK, ABL.REF_HUE, ABL.ROW_HUE, ABL.style


def read(path):
    """{series: {metric: {stop: value}}} and {series: run} of a table."""
    curves, runs = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            runs[r["series"]] = r["run"]
            for key, _ in METRICS:
                curves.setdefault(r["series"], {}).setdefault(key, {})[
                    int(r["stop_k"])] = float(r[key])
    return curves, runs


def log_steps(ax, ticks=TICKS):
    """Log scale with the ticks of the stops. On the log axis, 150 and 166
    are too near for two labels on one line: the label 150 goes one line
    lower."""
    ax.set_xscale("log")
    ax.set_xticks(ticks, ["\n150" if t == 150 else str(t) for t in ticks])
    ax.minorticks_off()


def reference_figure(new, attention, out):
    """The two reference trainings with each head: one panel for each metric."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (key, name) in zip(axes, METRICS):
        for series, hue in SEED_HUES.items():
            for (head, line), curves in zip(HEADS, (new, attention)):
                points = sorted(curves.get(series, {}).get(key, {}).items())
                if points:
                    ax.plot(*zip(*points), color=hue, lw=2, ls=line, marker="o", ms=6,
                            mfc=hue if line == "-" else "white",
                            label=f"{head}, {series[len('Reference, '):]}")
        if key == "gm_mase":
            ax.axhline(1.0, color="#8c8c8c", ls=":", lw=1.2, label="seasonal naive")
        log_steps(ax)
        ax.set_xlabel("backbone steps (thousands, log scale)", color=INK)
        ax.set_ylabel(f"{name} (lower is better)", color=INK)
        ax.set_title(name, color=INK, fontsize=11)
        style(ax)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", frameon=False, fontsize=9, ncol=3)
    fig.suptitle("The two reference trainings, scored with each head", color=INK,
                 x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def title(series, run):
    """The panel title: the label of the row in #482, or the series."""
    row = re.search(r"_ab(\d\d)_", run)
    if row and int(row[1]) in ABL.LABELS:
        return ABL.LABELS[int(row[1])]
    return r"Joint loss, $\tau$ = 0.3" if run == TAU03 else series


def order(item):
    """The rows of #482 in their order, then the other runs."""
    series, run = item
    row = re.search(r"_ab(\d\d)_", run)
    return (0, int(row[1]), series) if row else (1, 0, series)


def ablation_figure(new, runs, key, name, out):
    """Each other run of step4_scores.csv against the two references, all
    with the selected head: one panel for each run. Returns the number of
    panels."""
    others = sorted(((s, r) for s, r in runs.items() if s not in (SEED1, SEED2)),
                    key=order)
    if not others:
        return 0
    ref, ref2 = new.get(SEED1, {}).get(key, {}), new.get(SEED2, {}).get(key, {})
    label = "ablation" if all(order(o)[0] == 0 for o in others) else "run of the panel"
    values = [v for s in new for v in new[s][key].values()]
    low, high = min(values), max(values)
    pad = 0.08 * (high - low or 0.05)
    ncols = min(4, len(others))
    nrows = -(-len(others) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows + 0.9),
                             sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(others):]:
        ax.set_visible(False)
    for ax, (series, run) in zip(axes.flat, others):
        if ref:
            ax.plot(*zip(*sorted(ref.items())), color=REF_HUE, lw=2, marker="o", ms=5,
                    label="reference, seed 1")
        if ref2:
            ax.plot(*zip(*sorted(ref2.items())), color=REF_HUE, lw=1.6, ls="--",
                    marker="o", ms=5, mfc="white", label="reference, seed 2")
        ABL.band(ax, ref, ref2)
        ax.plot(*zip(*sorted(new[series][key].items())), color=ROW_HUE, lw=2,
                marker="o", ms=6, mec=ROW_HUE, label=label)
        ax.set_title(title(series, run), color=INK, fontsize=10)
        ax.set_ylim(low - pad, high + pad)
        style(ax)
    for col in range(ncols):
        last = max(r for r in range(nrows) if r * ncols + col < len(others))
        axes[last, col].xaxis.set_tick_params(labelbottom=True)
        axes[last, col].set_xlabel("backbone steps (thousands, log scale)", color=INK)
    log_steps(axes[0, 0], [10, 25, 50, 100, 166])
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{name} (lower is better)", color=INK)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", frameon=False, ncol=2)
    fig.suptitle(f"{name} with the selected head, against the two references", color=INK,
                 x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (2.6 * nrows + 0.9)))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return len(others)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", type=Path, default=HERE.parent / "results" / "step4_scores.csv")
    p.add_argument("--attention", type=Path, default=ABLATIONS / "results" / "gm_crps.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    new, runs = read(a.scores)
    attention, _ = read(a.attention)
    plots = a.out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    reference_figure(new, attention, plots / "step4_reference_curves.png")
    print(f"wrote {plots / 'step4_reference_curves.png'}")
    for key, name in METRICS:
        out = plots / f"step4_ablation_{key}_steps.png"
        n = ablation_figure(new, runs, key, name, out)
        print(f"wrote {out}: {n} runs" if n else "no ablation score yet: no ablation figure")


if __name__ == "__main__":
    main()
