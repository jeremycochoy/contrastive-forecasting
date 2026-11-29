"""For each run of cf#482: the legs of its losses CSVs on elisa, joined as the figures do (a
later leg replaces the rows from its first step), and the gaps in the steps they cover. A gap
of 2 steps or less is the skip of a step with a non-finite loss.

Output: results/loss_coverage.txt (one line per run: its legs, the first and the last step
covered, the gaps of more than 2 steps).
Usage: python3 check_loss_gaps.py [--out <file>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-482")


def legs(run):
    name = re.compile(rf"{re.escape(run)}(_r\d+)?_losses\.csv")
    out = []
    for p in (CF / run / "ckpt").glob("*_losses.csv"):
        if name.fullmatch(p.name):
            with open(p) as f:
                steps = [int(r["step"]) for r in csv.DictReader(f) if r["step"].isdigit()]
            if steps:
                out.append((steps[0], steps[-1], p.name, steps))
    return sorted(out)


def coverage(run):
    covered = set()
    for first, _, _, steps in legs(run):
        covered = {s for s in covered if s < first} | set(steps)
    covered = sorted(covered)
    gaps = [(a, b) for a, b in zip(covered, covered[1:]) if b - a > 1]
    return covered, gaps


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "loss_coverage.txt")
    a = p.parse_args(argv)
    lines = []
    for folder in sorted(CF.glob("g166b_w320e6f6_ab*")):
        run = folder.name
        leg_list = legs(run)
        if not leg_list:
            continue
        covered, gaps = coverage(run)
        big = [(x, y) for x, y in gaps if y - x > 2]
        lines.append(f"{run[len('g166b_w320e6f6_'):]:28s} legs {[(f, l) for f, l, *_ in leg_list]}  "
                     f"steps {covered[0]}..{covered[-1]}, gaps > 2 steps: {big}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
