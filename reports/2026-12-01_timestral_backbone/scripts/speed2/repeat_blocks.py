"""The claims of gate 3 against the losses of the runs of pair_repeat.py (#513, speed round 3). For each setup and term:
the gaps of step 1 between the 2 codes and between 2 runs of one code, the median gap of one step over the value in
5 ranges of steps, then for each block of 50 steps old - new, the spreads old 1 - old 2 and new 1 - new 2, the Welch t,
and the flags "above both" (|old - new| above both spreads) and "|t| >= 4". The setup with real rows also gives
old_ieee_1 - new.

    python3 repeat_blocks.py results/speed2/repeat > results/speed2/repeat/blocks.txt
"""
import csv
import gzip
import math
import sys
from pathlib import Path
from statistics import mean, variance

BLOCK, STEPS = 50, 300
RANGES = ((1, 1), (2, 2), (3, 10), (11, 50), (51, 300))   # the steps of the median gaps
TERMS = ("loss", "l_align", "l_joint", "l_rep", "sigreg_e", "sigreg_h")


def runs_of(folder, setup):
    """{run name: [the values of each term at each step]}."""
    out = {}
    for path in sorted(folder.glob(f"{setup}_*_losses.csv.gz")):
        with gzip.open(path, "rt") as f:
            out[path.name[len(setup) + 1:-len("_losses.csv.gz")]] = list(csv.DictReader(f))
    return out


def first_gaps(first, pairs):
    """The smallest and the largest gap of step 1 over the value, for the pairs of runs."""
    gaps = [abs(first[a] - first[b]) / abs(first[b]) for a, b in pairs]
    return f"{min(gaps):.1e} to {max(gaps):.1e}"


def median_gaps(values, pairs):
    """The median over the pairs and the steps of each range of |a - b| / |b| at one step."""
    out = []
    for first, last in RANGES:
        gaps = sorted(abs(values[a][s] - values[b][s]) / abs(values[b][s])
                      for a, b in pairs for s in range(first - 1, last))
        out.append(f"{first}-{last} {gaps[len(gaps) // 2]:.1e}")
    return ", ".join(out)


def term_lines(runs, term):
    values = {name: [float(r[term]) for r in rows] for name, rows in runs.items()}
    old = [n for n in runs if n.startswith("old_") and "ieee" not in n]
    new = [n for n in runs if n.startswith("new_")]
    first = {n: v[0] for n, v in values.items()}
    pairs = lambda group: [(a, b) for i, a in enumerate(group) for b in group[i + 1:]]
    line = (f"{term}: step 1, old - new {first_gaps(first, [(o, n) for o in old for n in new])}, old - old "
            f"{first_gaps(first, pairs(old))}, new - new {first_gaps(first, pairs(new))}")
    if "old_ieee_1" in runs:
        line += f", old_ieee_1 - new {first_gaps(first, [('old_ieee_1', n) for n in new])}"
    lines = [line, "  step 1: " + "  ".join(f"{n} {v:.9g}" for n, v in first.items())]
    lines += [f"  the median gap of one step, {name}: {median_gaps(values, group)}" for name, group in (
        ("old - new", [(o, n) for o in old for n in new]), ("old - old", pairs(old)), ("new - new", pairs(new)))]
    blocks = {n: [mean(v[i:i + BLOCK]) for i in range(0, STEPS, BLOCK)] for n, v in values.items()}
    for b in range(STEPS // BLOCK):
        o, w = [blocks[n][b] for n in old], [blocks[n][b] for n in new]
        d, spreads = mean(o) - mean(w), (o[0] - o[1], w[0] - w[1])
        t = d / math.sqrt(variance(o) / len(o) + variance(w) / len(w))
        flags = " above both" * all(abs(d) > abs(s) for s in spreads) + " |t| >= 4" * (abs(t) >= 4)
        ieee = f", old_ieee_1 - new {blocks['old_ieee_1'][b] - mean(w):+.2e}" if "old_ieee_1" in runs else ""
        lines.append(f"  block {b + 1}: old - new {d:+.3e}, old 1 - old 2 {spreads[0]:+.2e}, new 1 - new 2 "
                     f"{spreads[1]:+.2e}, t {t:+.1f}{ieee}{flags}")
    return lines


def main():
    folder = Path(sys.argv[1])
    for setup in ("align", "real", "contrastive"):
        runs = runs_of(folder, setup)
        print(f"{setup}: the runs {', '.join(runs)}")
        for term in (t for t in TERMS if t in next(iter(runs.values()))[0]):
            print("\n".join(term_lines(runs, term)))


if __name__ == "__main__":
    main()
