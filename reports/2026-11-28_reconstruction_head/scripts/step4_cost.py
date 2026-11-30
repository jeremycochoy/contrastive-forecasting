"""Estimate the cost of step 4 of #486 from the times of the trial.

Step 4 scores one head for each of 152 checkpoints of #482: 19 runs (the
reference, its second training ab00 and the 17 ablations ab01 to ab17) x 8
stops (10k, 25k, 50k, 75k, 100k, 125k, 150k and 166k steps). Each checkpoint
has its own backbone, so heads of different checkpoints share no pass.

The head is `block_wide` with K = 0. Reads results/speed.json and
results/eval_times.txt of the trial. Writes results/step4_cost.csv, one line
for each quantity:
  training time of one checkpoint   pass seconds + head seconds (speed.json),
                                    the compute time of one head seed
  score time of one checkpoint      the mean of the 3 block_wide scores
                                    (configs_seconds). Two scores ran at once
                                    on one loaded RTX 4090.
  the training, the scores and the total of the 152 checkpoints, in GPU-hours
  the total with 3 head seeds in one process: the heads share the pass, so the
  training adds 2 x head seconds, and the score adds 2 scores

A GPU-hour is one hour of one GPU. In the trial, 2 scores share the GPU, so
one score takes half of its time as GPU time. The values with one score at a
time count a score as its full time. A score alone is not measured.

The training is compute time only: the start of a process and the wait for the
stream are not in it. The control probe is one process with one head of 500
steps: 104.8 s of wall time for 75.2 s of compute time (speed.json).

Usage: python3 step4_cost.py [--out <report folder>]
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIATION = "block_wide"
SEEDS = (20260722, 20260723, 20260724)
RUNS, STOPS = 19, 8
CHECKPOINTS = RUNS * STOPS
AT_ONCE = 2                 # the scores of the trial that shared the GPU
CONFIGS = 97
HOUR = 3600.0


def training_seconds(results):
    """``(pass seconds, head seconds)`` of one ``block_wide`` head, K = 0."""
    record = json.loads((results / "speed.json").read_text())[VARIATION]
    if record["rollout_depth"] != 0 or record["head_seed"] not in SEEDS:
        raise SystemExit(f"speed.json: {VARIATION} is not K = 0 of a trial seed")
    return record["pass_seconds"], record["head_seconds"]


def score_seconds(results):
    """The time of each of the 3 ``block_wide`` scores, from eval_times.txt."""
    table = (results / "eval_times.txt").read_text().split("\n\n")[0]
    seconds = {}
    for row in csv.DictReader(table.splitlines(), delimiter="\t"):
        variation, seed = row["head"].rsplit("_s", 1)
        if variation == VARIATION:
            if int(row["configs"]) != CONFIGS:
                raise SystemExit(f"eval_times.txt: {row['head']} has "
                                 f"{row['configs']} configs, not {CONFIGS}")
            seconds[int(seed)] = float(row["configs_seconds"])
    if set(seconds) != set(SEEDS):
        raise SystemExit(f"eval_times.txt: {VARIATION} has seeds {sorted(seconds)}")
    return [seconds[s] for s in SEEDS]


def hours(seconds):
    return seconds / HOUR


def lines(pass_s, head_s, scores):
    """The lines of the CSV: ``(head seeds, quantity, value, unit, how)``."""
    score = statistics.fmean(scores)
    train = pass_s + head_s
    train_3 = pass_s + 3 * head_s
    n = CHECKPOINTS
    train_all = hours(n * train)
    score_all = hours(n * score / AT_ONCE)
    score_all_one = hours(n * score)
    train_all_3 = hours(n * train_3)
    score_all_3 = hours(n * 3 * score / AT_ONCE)
    score_all_3_one = hours(n * 3 * score)
    return [
        (1, "training time of one checkpoint", train, "s",
         f"pass {pass_s:.1f} s + head {head_s:.1f} s"),
        (1, "score time of one checkpoint", score, "s",
         "mean of the 3 block_wide scores "
         f"({', '.join(f'{s:.1f}' for s in scores)} s), {AT_ONCE} at once on "
         "a loaded RTX 4090"),
        (1, f"training of {n} checkpoints", train_all, "GPU-hours",
         f"{n} x {train:.1f} s"),
        (1, f"scores of {n} checkpoints, {AT_ONCE} at once", score_all,
         "GPU-hours", f"{n} x {score:.1f} s / {AT_ONCE}"),
        (1, f"scores of {n} checkpoints, one score at a time",
         score_all_one, "GPU-hours", f"{n} x {score:.1f} s"),
        (1, f"total of {n} checkpoints, {AT_ONCE} scores at once",
         train_all + score_all, "GPU-hours",
         f"{train_all:.1f} + {score_all:.1f}"),
        (1, f"total of {n} checkpoints, one score at a time",
         train_all + score_all_one, "GPU-hours",
         f"{train_all:.1f} + {score_all_one:.1f}"),
        (3, f"total of {n} checkpoints with 3 head seeds in one process, "
            f"{AT_ONCE} scores at once",
         train_all_3 + score_all_3, "GPU-hours",
         f"each checkpoint: training {train_3:.1f} s (pass + 3 x head) and 3 "
         f"scores of {score:.1f} s. {train_all_3:.1f} + {score_all_3:.1f} "
         f"(one score at a time: {train_all_3 + score_all_3_one:.1f})"),
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    results = p.parse_args(argv).out / "results"
    rows = lines(*training_seconds(results), score_seconds(results))
    with open(results / "step4_cost.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variation", "k", "head_seeds", "quantity", "value",
                         "unit", "how"])
        for seeds, quantity, value, unit, how in rows:
            writer.writerow([VARIATION, 0, seeds, quantity, f"{value:.1f}",
                             unit, how])
    print((results / "step4_cost.csv").read_text())


if __name__ == "__main__":
    main()
