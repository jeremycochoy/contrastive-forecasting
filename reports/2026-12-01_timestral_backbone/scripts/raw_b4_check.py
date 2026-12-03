"""The raw B4 forecasts of a backbone, before score.py replaces NaN and inf with 0 (#513, run brief of round 4, and
the PR comment of Sol in round 6).

It runs main() of score.py with the arguments after --, and wraps 2 methods of score.Forecaster. __init__ gives each
configuration its own counts. b4 counts each raw array [n, Q, horizon, 1] of a pass: Forecaster.forecasts receives
it, and only then calls np.nan_to_num (score.py:250). It writes <out>/raw_check.csv (one row for each configuration:
the passes, the windows, the values, the NaN, +inf and -inf counts, the smallest and the largest finite value) and
<out>/raw_check.txt (the totals, the time and the peak GPU memory of the process, torch.cuda.max_memory_reserved,
without the CUDA context). score.py also writes all_results.csv and summary.txt to <out>.

    python3 raw_b4_check.py --code <code folder> -- --backbone X.pth --head Y.pth --out <folder> [--context 1024]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True, help="the code folder: score.py and its modules")
    p.add_argument("score_args", nargs=argparse.REMAINDER, help="-- then the arguments of score.py")
    a = p.parse_args()
    rest = a.score_args[1:] if a.score_args[:1] == ["--"] else a.score_args
    sys.path.insert(0, str(Path(a.code).resolve()))
    import torch
    import score

    forecasters = []
    init, b4 = score.Forecaster.__init__, score.Forecaster.b4

    def counted_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.raw = dict(passes=0, windows=0, values=0, nan=0, posinf=0, neginf=0, min=np.inf, max=-np.inf)
        forecasters.append(self)

    def counted_b4(self, x):
        raw = b4(self, x)
        c = self.raw
        c["passes"] += 1
        c["windows"] += raw.shape[0]
        c["values"] += raw.size
        c["nan"] += int(np.isnan(raw).sum())
        c["posinf"] += int(np.isposinf(raw).sum())
        c["neginf"] += int(np.isneginf(raw).sum())
        finite = raw[np.isfinite(raw)]
        if finite.size:
            c["min"], c["max"] = min(c["min"], float(finite.min())), max(c["max"], float(finite.max()))
        return raw

    score.Forecaster.__init__, score.Forecaster.b4 = counted_init, counted_b4
    args = score.parse_args(rest)
    if args.resume:
        raise SystemExit("no --resume: each configuration must run")
    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    score.main(rest)
    seconds = time.time() - started
    names = [score.config_name(d, t)[0] for d, t in score.configs(args.configs)]
    assert len(names) == len(forecasters), (len(names), len(forecasters))
    out = Path(args.out)
    keys = ["passes", "windows", "values", "nan", "posinf", "neginf", "min", "max"]
    with open(out / "raw_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config"] + keys)
        for name, fc in zip(names, forecasters):
            w.writerow([name] + [fc.raw[k] for k in keys])
    total = {k: sum(fc.raw[k] for fc in forecasters) for k in keys[:6]}
    bad = [n for n, fc in zip(names, forecasters) if fc.raw["nan"] + fc.raw["posinf"] + fc.raw["neginf"]]
    empty = [n for n, fc in zip(names, forecasters) if fc.raw["values"] == 0]
    peak = torch.cuda.max_memory_reserved() / 2 ** 20 if torch.cuda.is_available() else float("nan")
    lines = [f"context {args.context or 'the window of the backbone'}: {len(names)} configurations, "
             f"{total['passes']} passes, {total['windows']} windows, {total['values']:,} raw values",
             f"NaN {total['nan']}, +inf {total['posinf']}, -inf {total['neginf']}; "
             f"configurations with a non-finite value: {len(bad)} {bad if bad else ''}".rstrip(),
             f"configurations with no raw value: {len(empty)} {empty if empty else ''}".rstrip(),
             f"finite values from {min(fc.raw['min'] for fc in forecasters):.6g} to "
             f"{max(fc.raw['max'] for fc in forecasters):.6g}",
             f"time {seconds:.0f} s; peak GPU memory of the process {peak:.0f} MiB (torch reserved, without the CUDA "
             f"context)",
             "RAW CHECK: " + ("PASS" if not bad and not empty else "FAIL")]
    (out / "raw_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
