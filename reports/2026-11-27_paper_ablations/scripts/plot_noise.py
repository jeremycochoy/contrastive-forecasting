"""The noise of one training (#482): how far two GM-MASE scores of the same recipe differ.

Left: the GM-MASE of the reference, of its second training (another seed, REF2 of
plot_ablations.py) and of the 3 cooldowns of #425 (from 100k, and from 125k with 2 seeds),
at their stops. Each cooldown starts from its stop on the reference curve.
Right: the size of three kinds of gap between two scores, one dot per gap:
  - two full trainings of the reference at the same stop (the reference and REF2);
  - two seeds of the cooldown from 125k at the same stop (they share the first 125k steps);
  - the reference between two neighbouring stops from 50k on: its own training progress
    and the noise together (the cooldowns are out: their learning rate falls).

Inputs (read only): the score files of #425 in hp64/ff/results (the reference and its
cooldowns) and of REF2 in cf-482/ff/results (``score_<run>_bb<k>k_h30k_control.txt``).
Output: plots/noise_of_one_training.png of the report.

Usage: python3 plot_noise.py [--ref-ff <folder>] [--ablation-ff <folder>] [--out <report folder>]
"""
import argparse
import importlib.util
import statistics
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


def plot_curves(ax, ref, ref2, cools):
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
    ax.set_ylabel("GM-MASE (lower is better)", color=INK)
    ax.set_title("The reference, its second training and its cooldowns", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style(ax)


def plot_gaps(ax, kinds):
    """One row of dots per kind of gap, with a mark at the median. The label gives the stops."""
    names = []
    for y, (name, (values, stops), hue) in enumerate(kinds):
        span = f"{min(stops)}k to {max(stops)}k" if stops else "no stop yet"
        names.append(f"{name}\n({len(values)} gaps, {span})")
        if not values:
            continue
        ax.plot(values, [y] * len(values), "o", color=hue, ms=8, mec="white", mew=1.5)
        mid = statistics.median(values)
        ax.plot([mid, mid], [y - 0.2, y + 0.2], color=INK, lw=2)
        ax.text(mid, y + 0.25, f"median {mid:.4f}", ha="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(kinds)), names)
    ax.set_ylim(-0.6, len(kinds) - 0.3)
    ax.set_xlabel("size of the gap in GM-MASE", color=INK)
    ax.set_title("How far two scores of the same recipe differ", color=INK, fontsize=11)
    style(ax)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref-ff", default=ABL.REF_FF)
    p.add_argument("--ablation-ff", default=ABL.ABLATION_FF)
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    ref, ref2 = curve(a.ref_ff, REF), curve(a.ablation_ff, REF2)
    cools = [curve(a.ref_ff, REF + suffix) for suffix, *_ in COOLDOWNS]
    full, seed, step = gaps(ref, ref2, cools[1], cools[2])
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    plot_curves(left, ref, ref2, cools)
    plot_gaps(right, [("the reference, stop to stop (progress and noise)", step, REF_HUE),
                      ("2 seeds of a cooldown, same stop", seed, ROW_HUE),
                      ("2 full trainings, same stop", full, INK)])
    fig.tight_layout()
    (a.out / "plots").mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "plots" / "noise_of_one_training.png", dpi=130)
    plt.close(fig)
    for name, (values, stops) in (("full-training", full), ("cooldown seed", seed),
                                  ("reference stop to stop", step)):
        print(f"{name} gaps {[round(v, 4) for v in values]} at the stops {stops}")


if __name__ == "__main__":
    main()
