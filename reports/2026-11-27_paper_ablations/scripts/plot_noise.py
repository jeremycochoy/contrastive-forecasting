"""The noise of one training (#482): how far two GM-MASE scores of the same recipe differ.

Left: the GM-MASE of the reference, of its second training (another seed, REF2 of
plot_ablations.py) and of the 3 cooldowns of #425 (from 100k, and from 125k with 2 seeds),
at their stops. Each cooldown starts from its stop on the reference curve.
Right: the size of three kinds of gap between two scores, one dot per gap (hollow: a stop
before 50k). The dashed line is the noise that verdict_table.py uses: the largest
full-training gap from 50k on.
  - two full trainings of the reference at the same stop (the reference and REF2)
  - two seeds of the cooldown from 125k at the same stop (they share the first 125k steps)
  - the reference between two neighbouring stops from 50k on: its own training progress
    and the noise together (the cooldowns are out: their learning rate falls).

Inputs (read only): the score files of #425 in hp64/ff/results (the reference and its
cooldowns) and of REF2 in cf-482/ff/results (``score_<run>_bb<k>k_h30k_control.txt``).
Output: plots/noise_of_one_training.png of the report. With --metric crps: the same
figure from the GM-CRPS of results/gm_crps.csv, in noise_of_one_training_crps.png.

Usage: python3 plot_noise.py [--metric mase|crps] [--ref-ff <folder>] [--ablation-ff <folder>]
           [--crps-table <gm_crps.csv>] [--out <report folder>]
"""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_482", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ABL = load_script("plot_ablations")
FROM_STOP = load_script("verdict_table").FROM_STOP
REF, REF2, score = load_script("make_runs").REF, ABL.REF2, ABL.score
INK, REF_HUE, ROW_HUE, style = ABL.INK, ABL.REF_HUE, ABL.ROW_HUE, ABL.style
COOL_HUE = "#e07b25"
# The cooldowns of #425: (run suffix, label, hue, dashed, the reference stop it starts from)
COOLDOWNS = [("_cd100to1em6", "cooldown from 100k", COOL_HUE, False, 100),
             ("_cd125to1em6", "cooldown from 125k, seed 1", ROW_HUE, False, 125),
             ("_cd125to1em6_seed2", "cooldown from 125k, seed 2", ROW_HUE, True, 125)]
STOPS = sorted(set(ABL.STOPS) | {140})


def curve(ff, run):
    """{stop in k: GM-MASE} of one run, for the stops with a score file."""
    return {k: v for k in STOPS if (v := score(ff, run, k)) is not None}


def gaps(ref, ref2, cool1, cool2):
    """(full-training gaps, cooldown seed gaps, the reference's neighbouring-stop gaps from 50k on),
    each with the stops it covers."""
    same = lambda a, b: ([abs(a[k] - b[k]) for k in a if k in b], [k for k in a if k in b])
    ks = [k for k in ref if k >= 50]
    step = [abs(ref[b] - ref[a]) for a, b in zip(ks, ks[1:])]
    return same(ref, ref2), same(cool1, cool2), (step, ks)


def table_curves(path, metric):
    """The curves from results/gm_crps.csv ({stop: value} of each): the reference, its
    second training and the cooldowns, with the metric column."""
    import csv
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["series"], {})[int(r["stop_k"])] = float(r[metric])
    cool = lambda s: rows.get(f"Reference cooldown {s}", {})
    return (rows.get("Reference, seed 1", {}), rows.get("Reference, seed 2", {}),
            [cool("cd100to1em6"), cool("cd125to1em6"), cool("cd125to1em6_seed2")])


def plot_curves(ax, ref, ref2, cools, name="GM-MASE"):
    ax.plot(*zip(*ref.items()), color=REF_HUE, lw=2, marker="o", ms=5, label="reference, seed 1")
    if ref2:
        ax.plot(*zip(*ref2.items()), color=REF_HUE, lw=1.6, ls="--", marker="o", ms=5,
                mfc="white", label="reference, seed 2")
    for (_, label, hue, dashed, start), points in zip(COOLDOWNS, cools):
        if points and start in ref:
            points = {start: ref[start], **points}
            ax.plot(*zip(*points.items()), color=hue, lw=2, ls="--" if dashed else "-",
                    marker="o", ms=5, mfc="white" if dashed else hue, label=label)
    ax.set_xlabel("steps (thousands)", color=INK)
    ax.set_ylabel(f"{name} (lower is better)", color=INK)
    ax.set_title("The reference, its second training and its cooldowns", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)


def dot_offsets(values):
    """Vertical offsets that separate the dots of near-equal gaps: above and below the line."""
    offsets = []
    for v in values:
        near = sum(abs(v - u) < 7e-4 for u in values[:len(offsets)])
        offsets.append(0.13 * ((near + 1) // 2) * (1 if near % 2 else -1) if near else 0.0)
    return offsets


def verdict_noise(values, stops):
    """The largest gap from 50k on (the noise of verdict_table.py), or None."""
    return max((v for v, k in zip(values, stops) if k >= FROM_STOP), default=None)


def plot_gaps(ax, kinds, name="GM-MASE", level=None):
    """One row of dots per kind of gap. The label gives the number of gaps and their stops.
    level: the noise of one training of the verdicts, a dashed line."""
    names = []
    for y, (kind, (values, stops), hue) in enumerate(kinds):
        span = f"{min(stops)}k to {max(stops)}k" if stops else "no stop yet"
        early = any(k < FROM_STOP for k in stops)
        names.append(f"{kind}\n({len(values)} gaps, {span}{f'; hollow: before {FROM_STOP}k' if early else ''})")
        for v, k, d in zip(values, stops, dot_offsets(values)):
            fill, edge, size = (hue, "white", 8) if k >= FROM_STOP else ("white", hue, 6.5)
            ax.plot(v, y + d, "o", color=hue, mfc=fill, mec=edge, ms=size, mew=1.5)
    if level is not None:
        ax.axvline(level, color=INK, lw=1, ls="--", zorder=0)
        ax.text(level, len(kinds) - 0.42, f"noise of one training: {level:.4f} ", color=INK,
                fontsize=8.5, ha="right", va="center")
    ax.set_yticks(range(len(kinds)), names)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_ylim(-0.6, len(kinds) - 0.3)
    ax.set_xlabel(f"size of the gap in {name}", color=INK)
    ax.set_title("How far two scores of the same recipe differ", color=INK, fontsize=11)
    style(ax)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref-ff", default=ABL.REF_FF)
    p.add_argument("--ablation-ff", default=ABL.ABLATION_FF)
    p.add_argument("--metric", choices=("mase", "crps"), default="mase")
    p.add_argument("--crps-table", type=Path, default=HERE.parent / "results" / "gm_crps.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    if a.metric == "crps":
        ref, ref2, cools = table_curves(a.crps_table, "gm_crps")
        name, png = "GM-CRPS", "noise_of_one_training_crps.png"
    else:
        ref, ref2 = curve(a.ref_ff, REF), curve(a.ablation_ff, REF2)
        cools = [curve(a.ref_ff, REF + suffix) for suffix, *_ in COOLDOWNS]
        name, png = "GM-MASE", "noise_of_one_training.png"
    full, seed, step = gaps(ref, ref2, cools[1], cools[2])
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    plot_curves(left, ref, ref2, cools, name)
    plot_gaps(right, [("the reference, stop to stop (progress and noise)", step, REF_HUE),
                      ("2 seeds of a cooldown, same stop", seed, ROW_HUE),
                      ("2 full trainings, same stop", full, INK)], name, verdict_noise(*full))
    fig.tight_layout()
    (a.out / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "plots" / png, dpi=130)
    plt.close(fig)
    for name, (values, stops) in (("full-training", full), ("cooldown seed", seed),
                                  ("reference stop to stop", step)):
        print(f"{name} gaps {[round(v, 4) for v in values]} at the stops {stops}")


if __name__ == "__main__":
    main()
