"""Gate 3 of the head speed round (cf#513): the losses of head runs of the old code and of the new code on the same
rows, with the same seed (head_run.py --save-dir <folder>: the losses CSV h_losses.csv of each run). Each run is
label=folder. The first run is the reference: the gate compares the others with it.

For each block of --block steps: the mean loss of each run, and its difference with the reference. The spread of the
old code in a block: from the lowest to the highest mean of its runs (the reference and each run that --new does not
name). The new code passes a block when the mean of its runs (--new) is inside this spread. With 2 runs or more of
each code, also the Welch t of the difference of the 2 means. For 2 codes with the same distribution, the mean of 3
runs is inside the range of 3 runs with a probability of 0.63 (200,000 draws of normal values): 6.3 of 10 blocks.
Also the relative difference of the loss of each step with the reference: its median and its largest value.
    python3 pair.py old=out/pair/old new=out/pair/new old2=out/pair/old2 eager=out/pair/old_eager --new new
"""
import argparse
import csv
import os
import statistics


def losses(folder):
    with open(os.path.join(folder, "h_losses.csv")) as f:
        return [float(row["loss"]) for row in csv.DictReader(f)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("reference", help="label=folder of the first run of the old code")
    p.add_argument("runs", nargs="+", help="label=folder of the other runs")
    p.add_argument("--new", nargs="+", default=[], help="the labels of the runs of the new code")
    p.add_argument("--block", type=int, default=200)
    args = p.parse_args()
    ref_label, ref = args.reference.split("=")
    runs = {label: losses(folder) for label, folder in (r.split("=") for r in args.runs)}
    base = losses(ref)
    n = min(len(base), *map(len, runs.values()))
    print(f"reference {ref_label}: {len(base)} steps, compared on {n} steps, blocks of {args.block}")
    for label, loss in runs.items():
        rel = [abs(a - b) / abs(b) for a, b in zip(loss[:n], base[:n])]
        same = sum(a == b for a, b in zip(loss[:n], base[:n]))
        print(f"{label}: steps with the same loss {same} of {n}, relative difference median "
              f"{statistics.median(rel):.2e}, largest {max(rel):.2e}")
    blocks = range(0, n - n % args.block, args.block)

    def mean(xs, i):
        return statistics.fmean(xs[i:i + args.block])
    print("block   " + "  ".join([f"{ref_label:>9}"] + [f"{label:>9} diff" for label in runs]))
    inside = []
    for i in blocks:
        diffs = {label: mean(loss, i) - mean(base, i) for label, loss in runs.items()}
        old = [0.0] + [d for label, d in diffs.items() if label not in args.new]
        news = [diffs[label] for label in args.new]
        new = statistics.fmean(news) if news else 0.0
        inside.append(min(old) <= new <= max(old))
        welch = ""
        if len(old) > 1 and len(news) > 1:
            se = (statistics.variance(old) / len(old) + statistics.variance(news) / len(news)) ** 0.5
            welch = f", Welch t {(new - statistics.fmean(old)) / se:+.1f}"
        print(f"{i + 1:>5}-{i + args.block:<5} {mean(base, i):.6f} " + "  ".join(f"{d:+.2e}" for d in diffs.values())
              + f"   old code {min(old):+.2e} to {max(old):+.2e}, mean of the new runs {new:+.2e}{welch}")
    if args.new:
        print(f"the mean of the new runs is inside the spread of the old code in {sum(inside)} of {len(inside)} blocks")


if __name__ == "__main__":
    main()
