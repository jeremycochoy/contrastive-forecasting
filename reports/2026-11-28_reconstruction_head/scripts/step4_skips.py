"""The NaN or Inf skips and the 429 lines of each step-4 training (#486).

A step-4 training is one train log <run>/logs/train_<stops>.log of a step-4
folder (run_step4.sh): one process that trains the heads of some stops of one
run on one stream. A log of the box can hold two process starts: the first box
run and the restart of 2026-11-30, 19:34 UTC. For each log of a run of
results/step4_scores.csv:
  - stops: the stops that the log trains (its lines "Training for"). The name
    of the log gives the stops of its piece, and a piece skips a stop that
    has its score.
  - starts: the process starts in the log (the line of train_heads_tf32).
  - skipped_batches: the steps at which each head of the log skipped its
    batch (the line "NaN/Inf loss detected, skipping batch"). A step that two
    starts log is one step. The script stops when two heads of one log have
    different steps.
  - lines_429: the lines "429 Client Error: Too Many Requests" of the stream.
The 3 data ablations have no score, so they are not in the output. The script
stops when the logs of a run do not train each scored stop of the run once.

Output: results/step4_skips.csv, one line for each log: folder (the name of
the step-4 folder), run, stops, log, starts, skipped_batches, lines_429.

Usage: python3 step4_skips.py [--scores <csv>] [--out <report folder>]
           <step-4 folder> ...
"""
import argparse
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
START = "train_heads_tf32: TF32 on"
TRAINS = re.compile(r"^\[qhead_.+_bb(\d+)k_h\d+k_.+\] Training for \d+ steps")
SKIP = re.compile(r"^\[qhead_(.+)\]\s+\[step (\d+)\] NaN/Inf loss detected, skipping batch")
TOO_MANY = "429 Client Error: Too Many Requests"


def scored_runs(path):
    """{run: the scored stops} of step4_scores.csv."""
    runs = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            runs.setdefault(r["run"], []).append(int(r["stop_k"]))
    return {run: sorted(stops) for run, stops in runs.items()}


def log_line(folder, run, log):
    """The line of one train log."""
    stops, steps, starts, too_many = set(), {}, 0, 0
    with open(log, errors="replace") as f:
        for text in f:
            starts += text.startswith(START)
            too_many += TOO_MANY in text
            if found := TRAINS.match(text):
                stops.add(int(found[1]))
            elif found := SKIP.match(text):
                steps.setdefault(found[1], set()).add(int(found[2]))
    if len({frozenset(s) for s in steps.values()}) > 1 or 0 < len(steps) < len(stops):
        raise SystemExit(f"{log}: the heads skipped different steps "
                         f"({ {h[-60:]: len(s) for h, s in steps.items()} })")
    return {"folder": folder.name, "run": run,
            "stops": " ".join(map(str, sorted(stops))), "log": log.name,
            "starts": starts,
            "skipped_batches": len(next(iter(steps.values()), ())),
            "lines_429": too_many}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", type=Path, default=HERE.parent / "results" / "step4_scores.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("folders", nargs="+", type=Path, help="the step-4 folders")
    a = p.parse_args(argv)
    runs, lines = scored_runs(a.scores), []
    for folder in a.folders:
        logs = sorted(folder.glob("*/logs/train_*.log"),
                      key=lambda l: (l.parents[1].name, int(l.stem.split("_")[1])))
        lines += [log_line(folder, l.parents[1].name, l) for l in logs
                  if l.parents[1].name in runs]
    for run, stops in runs.items():
        trained = sorted(int(k) for line in lines if line["run"] == run
                         for k in line["stops"].split())
        if trained != stops:
            raise SystemExit(f"{run}: the logs train the stops {trained}, "
                             f"step4_scores.csv has {stops}")
    path = a.out / "results" / "step4_skips.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    for line in lines:
        if line["skipped_batches"]:
            print(f"{line['folder']} {line['run']} {line['stops']}: "
                  f"{line['skipped_batches']} skipped batches for each head")
    print(f"{len(lines)} logs of {len({line['run'] for line in lines})} runs, "
          f"{sum(line['lines_429'] for line in lines)} lines 429 -> {path}")


if __name__ == "__main__":
    main()
