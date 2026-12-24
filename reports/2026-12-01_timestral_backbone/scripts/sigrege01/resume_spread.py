"""The resume check of a run of cf#513 against its own schedule and its own loss (run_align_cov_resume_brief.md).

After a resume at step S, the script reads the losses CSV of the resumed start and the losses CSV of the earlier start.
It checks:

- the first row of the resumed start is step S + 1, and the row counters go on (the rows of one step more).
- ema_tau at step S + 1 equals the schedule (ema_tau_at of train.py of the code folder, with the FLAGS of run.env).
- the learning rate: lr_at of train.py at step S + 1, and the lr of the first train.log line after S against lr_at at
  that step (train.log prints 3 digits).
- the loss of the first N steps after S against the spread of the earlier start over the steps LO to HI: the minimum,
  the maximum and the mean of each, and the count of steps inside the spread.

    python3 resume_spread.py --csv <resumed CSV> --prev-csv <CSV before> --code <code folder> --env <run.env>
        [--log <train.log of the resumed start>] --lo 79000 --hi 80000 [--n 500] [--note "<the start>"]
"""
import argparse
import csv
import math
import re
import shlex
import sys


def rows(path):
    with open(path) as f:
        return {int(r["step"]): r for r in csv.DictReader(f)}


def main():
    p = argparse.ArgumentParser()
    for k in ("--csv", "--prev-csv", "--code", "--env"):
        p.add_argument(k, required=True)
    p.add_argument("--log")
    p.add_argument("--lo", type=int, required=True)
    p.add_argument("--hi", type=int, required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--note", default="")
    a = p.parse_args()
    sys.path.insert(0, a.code)
    import train  # the code of the run: parse_args, lr_at, ema_tau_at

    found = re.search(r'^FLAGS="([^"]*)"', open(a.env).read(), re.M)
    args = train.parse_args(shlex.split(found.group(1)))
    new, prev = rows(a.csv), rows(a.prev_csv)
    s, first = max(prev), min(new)
    print(f"{args.run_name}{(' (' + a.note + ')') if a.note else ''}: the earlier start ends at step {s}, the resumed "
          f"start begins at step {first} ({'the next step' if first == s + 1 else 'NOT the next step'})")
    step_rows = train.data.step_rows(args.batch_size, mix=args.mix, arma_ratio=args.arma_ratio,
                                     composite_ratio=args.composite_ratio, crossfade_ratio=args.crossfade_ratio,
                                     triplets=args.triplets)
    per_hf = step_rows["real"] * args.channels
    per_synth = (step_rows["arma"] + step_rows["composite"]) * args.channels
    for c, per in (("hf_rows_consumed", per_hf), ("synth_rows_consumed", per_synth)):
        d = int(new[first][c]) - int(prev[s][c])
        print(f"{c}: {prev[s][c]} at step {s}, {new[first][c]} at step {first} (+{d}, one step: {per}): "
              f"{'continues' if d == per else 'DOES NOT CONTINUE'}")
    tau, want = float(new[first]["ema_tau"]), train.ema_tau_at(first, args)
    print(f"ema_tau at step {first}: {new[first]['ema_tau']}, the schedule of --steps {args.steps}: {want!r}: "
          f"{'equal' if tau == want else 'DIFFERENT'}")
    print(f"learning rate at step {first} (lr_at with the FLAGS of run.env): {train.lr_at(first, args)!r} "
          f"(schedule {args.schedule}, warmup {args.warmup} steps)")
    if a.log:
        for line in open(a.log, errors="replace"):
            m = re.match(r"^\[ *(\d+)\] .*\blr=(\S+)", line)
            if m and int(m.group(1)) > s:
                want = f"{train.lr_at(int(m.group(1)), args):.3g}"
                print(f"the first train.log line after the resume: step {m.group(1)}, lr={m.group(2)}, the schedule "
                      f"{want}: {'equal' if m.group(2) == want else 'DIFFERENT'}")
                break
    win = [float(prev[k]["loss"]) for k in range(a.lo, a.hi + 1) if k in prev]
    lo, hi = min(win), max(win)
    print(f"loss of the earlier start, steps {a.lo} to {a.hi} ({len(win)} rows): min {lo:.4f}, max {hi:.4f}, "
          f"mean {sum(win) / len(win):.4f}")
    got = [float(new[k]["loss"]) for k in range(first, first + a.n) if k in new]
    inside = sum(1 for v in got if lo <= v <= hi)
    print(f"loss after the resume, steps {first} to {first + len(got) - 1} ({len(got)} rows): min {min(got):.4f}, "
          f"max {max(got):.4f}, mean {sum(got) / len(got):.4f}; inside the spread at {inside} of {len(got)} steps")
    bad = sum(1 for k in new for c, v in new[k].items() if c != "step" and not math.isfinite(float(v)))
    print(f"non-finite values in the {len(new)} rows of the resumed start: {bad}")


if __name__ == "__main__":
    main()
