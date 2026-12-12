"""The resume check of a run of cf#513: the first steps after a resume against the same steps of a control run.

The method is the method of first_rows.py, at the first step after the save. The script reads the first N rows of the
losses CSV of the resumed start (<run>_r<n>_losses.csv) and the rows of the control at the same steps. It compares:

- the learning rate at the first step: lr_at of train.py of the code folder, with the FLAGS of the run.env of each run
  (the losses CSV has no learning rate column), and the lr of the first train.log line of each run after the save.
- ema_tau, the column of the losses CSV.
- the data rows: hf_rows_consumed, synth_rows_consumed and mixup_applied.

It also compares the last row of the earlier start of the run with the first row of the resumed start, and it counts
the non-finite values. The DropKey mask draws random numbers on the GPU, so the other columns can differ.

    python3 resume_rows.py --csv <resumed losses CSV> --prev-csv <losses CSV of the earlier start> --name <run>
        --ref-csv <losses CSV of the control> --ref-name <control run> --code <code folder>
        --env <run.env of the run> --ref-env <run.env of the control> [--log <train.log>] [--ref-log <train.log>]
        [--note "<the start>"] [--n 400]
"""
import argparse
import csv
import math
import re
import shlex
import sys

DATA = ["hf_rows_consumed", "synth_rows_consumed", "mixup_applied"]
FINITE = ["loss", "l_joint", "cos_forecast", "cos_latent", "gap_forecast", "gap_latent", "l_floor", "gap_negatives",
          "sigreg_e", "sigreg_h"]


def rows(path, lo=None, n=None):
    """The rows of the CSV with a step of lo or more, at most n of them, as {step: row}."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            s = int(r["step"])
            if lo is not None and s < lo:
                continue
            out[s] = r
            if n is not None and len(out) >= n:
                break
    return out


def flags(env):
    """The FLAGS of a run.env, as a list of arguments."""
    text = open(env).read()
    found = re.search(r'^FLAGS="([^"]*)"', text, re.M)
    if not found:
        raise SystemExit(f"{env}: no FLAGS line")
    return shlex.split(found.group(1))


def first_log_lr(path, after):
    """(step, lr text) of the first train.log line after the step 'after', or None."""
    if not path:
        return None
    for line in open(path, errors="replace"):
        found = re.match(r"^\[ *(\d+)\] .*\blr=(\S+)", line)
        if found and int(found.group(1)) > after:
            return int(found.group(1)), found.group(2)
    return None


def main():
    ap = argparse.ArgumentParser()
    for k in ("--csv", "--prev-csv", "--name", "--ref-csv", "--ref-name", "--code", "--env", "--ref-env"):
        ap.add_argument(k, required=True)
    ap.add_argument("--log")
    ap.add_argument("--ref-log")
    ap.add_argument("--note", default="")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import train  # the code of the run: lr_at and parse_args

    new = rows(a.csv, n=a.n)
    steps = sorted(new)
    first = steps[0]
    ref = rows(a.ref_csv, lo=first, n=len(steps))
    prev = rows(a.prev_csv)
    last_prev = max(prev)
    print("%s%s, the first %d logged steps of the resumed start (steps %d to %d)" % (
        a.name, (" (" + a.note + ")") if a.note else "", len(steps), first, steps[-1]))
    print("the earlier start: last row at step %d; the resumed start: first row at step %d (%s)" % (
        last_prev, first, "the next step" if first == last_prev + 1 else "NOT the next step"))
    run_args, ref_args = train.parse_args(flags(a.env)), train.parse_args(flags(a.ref_env))
    lr, lr_ref = train.lr_at(first, run_args), train.lr_at(first, ref_args)
    print("learning rate at step %d (lr_at of %s with the FLAGS of each run.env): this run %r, %s %r: %s" % (
        first, a.code.rstrip("/").rsplit("/", 1)[-1], lr, a.ref_name, lr_ref, "equal" if lr == lr_ref else "DIFFERENT"))
    got, got_ref = first_log_lr(a.log, first - 1), first_log_lr(a.ref_log, first - 1)
    if got and got_ref:
        print("first train.log line after the save: this run step %d lr=%s, %s step %d lr=%s: %s" % (
            got[0], got[1], a.ref_name, got_ref[0], got_ref[1],
            "equal" if got == got_ref else "DIFFERENT"))
    both = [s for s in steps if s in ref]
    print("rows of %s at the same steps: %d of %d" % (a.ref_name, len(both), len(steps)))
    for k in ["ema_tau"] + DATA:
        same = sum(1 for s in both if new[s][k] == ref[s][k])
        print("%-19s step %d: this run %s, %s %s; equal at %d of %d steps" % (
            k, first, new[first][k], a.ref_name, ref[first][k] if first in ref else "-", same, len(both)))
    mixed = sum(1 for s in both if new[s]["mixup_applied"] == "1")
    mixed_ref = sum(1 for s in both if ref[s]["mixup_applied"] == "1")
    print("mixup_applied = 1 (a draw of the CPU generator): this run at %d of %d steps, %s at %d" % (
        mixed, len(both), a.ref_name, mixed_ref))
    for k in DATA[:2]:
        print("%-19s the earlier start at step %d: %s; the resumed start at step %d: %s (difference %d)" % (
            k, last_prev, prev[last_prev][k], first, new[first][k], int(new[first][k]) - int(prev[last_prev][k])))
    bad = sum(1 for s in steps for k in FINITE if k in new[s] and not math.isfinite(float(new[s][k])))
    print("non-finite values in %d columns: %d" % (len(FINITE), bad))
    cols = [k for k in new[first] if k != "step"]
    same = [k for k in cols if first in ref and new[first][k] == ref[first][k]]
    print("step %d against %s:" % (first, a.ref_name))
    print("  equal: %s" % (", ".join(same) or "none"))
    print("  different: %s" % (", ".join(k for k in cols if k not in same) or "none"))


if __name__ == "__main__":
    main()
