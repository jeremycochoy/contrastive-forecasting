"""Gate 3 of the second speed round (#513), the control with no added noise: each run resumes the save of the setup with
the same weights and reads the same rows. The old code and the new code each run 2 times. The table gives the mean of
each block of 50 steps of each run, the spread of the 2 runs of one code, and the difference of the 2 codes. A run name
is a code with an option: old_ieee is the old code with float32 (IEEE) products in its series negatives, in place of
TF32. The setup with real rows reads the first rows of each batch of batches_real.pt (``--rows``). The Welch t of the
table holds the spread of all the runs of each code, for example 3 old runs and 3 new runs.

    python3 pair_repeat.py --work /home/jupyter/cf_runs/cf-513/speed3 --setup real --rows 48 --out out/repeat/real \
        --runs old_1,old_2,new_1,new_2,old_ieee_1 --table
    python3 pair_repeat.py --work /home/jupyter/cf_runs/cf-513/speed3 --setup align --rows 48 --out out/repeat/align \
        --runs old_1,old_2,new_1,new_2,old_3,new_3 --table
"""
import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, variance

import torch

import setups

BLOCK = 50
TERMS = ("loss", "l_align", "l_rep", "l_joint", "sigreg_e", "sigreg_h")


def ieee(c):
    """The old code with float32 (IEEE) products in its series negatives, in place of TF32."""
    forward = c.kernels.series_lse_forward
    c.kernels.series_lse_forward = lambda *a, **k: forward(*a, **{**k, "precision": "ieee"})


def fp32(c):
    """The new code with float32 products in its series negatives, in place of float16."""
    c.kernels.SERIES_DTYPE = torch.float32


OPTIONS = {"ieee": ieee, "fp32": fp32}


def code_of(run):
    """(the code folder, the option or None) of a run name: <code>[_<option>]_<n>."""
    parts = run.split("_")[:-1]
    return parts[0], (parts[1] if len(parts) > 1 else None)


def cut_batches(c, work, spec, rows, flags):
    """The path of batches_real.pt with ``rows`` rows in each batch: the first real rows, the first composite rows and
    the first crossfade rows, in the counts of data.step_rows of the code c."""
    path = work / f"batches_real_{rows}.pt"
    if not path.exists():
        a = c.train.parse_args(flags)
        n = c.data.step_rows(rows, a.mix, a.arma_ratio, a.composite_ratio, a.crossfade_ratio, a.triplets)
        full = c.data.step_rows(256, a.mix, a.arma_ratio, a.composite_ratio, a.crossfade_ratio, a.triplets)
        first = (0, full["real"], full["real"] + full["composite"])
        keep = torch.cat([torch.arange(f, f + k) for f, k in zip(first, (n["real"], n["composite"], n["cross"]))])
        torch.save([tuple(t[keep] for t in batch) for batch in torch.load(work / spec["batches"])], path)
    return path


def one(args, run, folder):
    """The work of one process: train.main of the code of the run, from the save of the setup."""
    code, option = code_of(run)
    c, spec = setups.load_code(args.work / "code" / code), setups.SETUPS[args.setup]
    if option:
        OPTIONS[option](c)
    flags = spec["flags"].split() + ["--batch-size", str(args.rows)]
    if "batches" in spec:
        setups.cycle_batches(c, cut_batches(c, args.work, spec, args.rows, flags))
    save = str(args.work / spec["save"])
    start = torch.load(f"{save[:-4]}_optimizer.pth", map_location="cpu", weights_only=False)["step"]
    c.train.main(flags + ["--steps", str(start + args.steps), "--resume", save, "--save-every", "1000000000",
                          "--save-at", "", "--log-every", "50", "--save-dir", str(folder), "--run-name", "pair"])


def losses(folder):
    with open(folder / "pair_losses.csv") as f:
        return list(csv.DictReader(f))


def block_means(rows, term):
    values = [float(r[term]) for r in rows]
    return [sum(values[i:i + BLOCK]) / BLOCK for i in range(0, len(values) - BLOCK + 1, BLOCK)]


def first_gap(a, b, term):
    """The first step where 2 runs give another value of the term, the gap of the first step over the value, and the
    largest gap of one step over the value."""
    gaps = [(int(x["step"]), abs(float(x[term]) - float(y[term])) / abs(float(x[term])))
            for x, y in zip(a, b) if float(x[term])]
    differ = [step for step, gap in gaps if gap > 0]
    return (differ[0] if differ else None), gaps[0][1], max(gap for _, gap in gaps)


def table(out):
    """The table of the runs in ``out``: the block means, then the 2 spreads and the difference of the codes."""
    runs = {p.name: losses(p) for p in sorted(out.iterdir()) if (p / "pair_losses.csv").exists()}
    lines = [f"{len(next(iter(runs.values())))} steps of each run, the means of the blocks of {BLOCK} steps"]
    for term in (t for t in TERMS if t in next(iter(runs.values()))[0]):
        means = {name: block_means(rows, term) for name, rows in runs.items()}
        lines.append(f"{term}:")
        lines += [f"  {name:<16}" + "".join(f"{v:>11.5f}" for v in m) for name, m in means.items()]
        groups = {code: [m for name, m in means.items() if code_of(name) == (code, None)] for code in ("old", "new")}
        if min(map(len, groups.values())) < 2:
            continue
        rows = [(f"{code} 1 - {code} 2", [x - y for x, y in zip(*groups[code][:2])]) for code in groups]
        blocks = {code: list(zip(*ms)) for code, ms in groups.items()}      # the runs of each block
        rows.append(("old - new (means)", [mean(o) - mean(n) for o, n in zip(blocks["old"], blocks["new"])]))
        # Welch: the standard error of the difference of the 2 means, from the spread of the runs of each code.
        se = [math.sqrt(variance(o) / len(o) + variance(n) / len(n)) for o, n in zip(blocks["old"], blocks["new"])]
        lines += [f"  {label:<16}" + "".join(f"{v:>+11.2e}" for v in values) for label, values in rows]
        lines.append(f"  {'old - new / se':<16}" + "".join(f"{d / e:>+11.1f}" for d, e in zip(rows[-1][1], se)))
        lines.append(f"  ({len(groups['old'])} old runs, {len(groups['new'])} new runs)")
        for x, y in ((x, y) for x in runs for y in runs if x < y):
            step, first, gap = first_gap(runs[x], runs[y], term)
            lines.append(f"  {x} and {y}: first other value at step {step}, gap of the first step {first:.1e}, "
                         f"largest gap of one step {gap:.1e}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, required=True, help="a folder with code/old, code/new, saves/ and the batches")
    p.add_argument("--setup", required=True, choices=setups.SETUPS)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", default="", help="the run names, comma separated: <code>[_<option>]_<n>")
    p.add_argument("--table", action="store_true", help="print the table of the runs in --out")
    p.add_argument("--one", nargs=2, metavar=("RUN", "FOLDER"), help="the work of one process")
    args = p.parse_args()
    if args.one:
        return one(args, args.one[0], Path(args.one[1]))
    for run in filter(None, args.runs.split(",")):
        folder = args.out / run
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "run.log", "w") as log:
            subprocess.run([sys.executable, __file__, "--one", run, str(folder)] + sys.argv[1:], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        for f in folder.glob("*.pth"):       # the last save of the run
            f.unlink()
        rates = [line.split() for line in open(folder / "run.log") if "steps/s" in line]
        print(f"{args.setup}, {run}: {rates[-1][rates[-1].index('steps/s') - 1] if rates else '-'} steps/s", flush=True)
    if args.table:
        print(table(args.out))


if __name__ == "__main__":
    main()
