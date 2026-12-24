"""The spread of gate 3 of the second speed round (#513): more runs of a code from the save of the setup, each with other
random noise in the weights (run_pair.noisy_save). One step of the 2 codes moves the weights apart by about 4e-4 of their
size (their bf16 gradients differ by about 2e-2), thus a noise of 1e-4 gives a control of the size of one step. The
table gives the mean of each block of 50 steps for each run of the noise of the call: the old and the new code. Then,
for each block, the difference of the means of the old runs and of the new runs, over its standard error (a Welch t
value). With the noise 1e-7, the 2 codes and the control of run_pair.py are also in the table.

    python3 pair_spread.py --work /workspace/speed --code c5 --setup real --pair out/pair/real --seeds 1,2,3,4
    python3 pair_spread.py --code base --label old --noise 1e-4 --setup real --pair out/pair/real --seeds 11,12,13
"""
import argparse
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

import run_pair
import setups

BLOCK = 50


def blocks(folder, term):
    with open(folder / "pair_losses.csv") as f:
        values = [float(row[term]) for row in csv.DictReader(f)]
    return [statistics.mean(values[i:i + BLOCK]) for i in range(0, len(values) - BLOCK + 1, BLOCK)]


def spread_folder(pair, label, noise):
    return pair.with_name(pair.name + "_spread" + ("" if label == "new" else f"_{label}")
                          + ("" if noise == 1e-7 else f"_n{noise:g}"))


def spread_runs(pair, label, noise):
    """{name: folder} of the runs of one code and one noise of this script."""
    return {f"{label}, noise {p.name}": p for p in sorted(spread_folder(pair, label, noise).glob("*"))
            if (p / "pair_losses.csv").exists()}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, default=Path("/workspace/speed"))
    p.add_argument("--code", required=True)
    p.add_argument("--label", default="new", choices=("new", "old"), help="the code is the old code or the new code")
    p.add_argument("--noise", type=float, default=1e-7, help="the size of the relative noise in the weights")
    p.add_argument("--setup", required=True, choices=setups.SETUPS)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--pair", type=Path, required=True, help="the --out folder of run_pair.py")
    p.add_argument("--seeds", default="1,2,3,4")
    args = p.parse_args()
    save = args.work / setups.SETUPS[args.setup]["save"]
    for seed in args.seeds.split(","):
        folder = spread_folder(args.pair, args.label, args.noise) / seed
        if (folder / "pair_losses.csv").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        start = run_pair.noisy_save(save, folder / "save", int(seed), args.noise)
        subprocess.run([sys.executable, run_pair.__file__, "--work", str(args.work), "--setup", args.setup, "--new", "-",
                        "--steps", str(args.steps), "--out", "-", "--one", args.code, str(start), str(folder)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for f in [*folder.glob("*.pth"), *(folder / "save").glob("*.pth")]:
            f.unlink()
    runs = {**spread_runs(args.pair, "old", args.noise), **spread_runs(args.pair, "new", args.noise)}
    if args.noise == 1e-7:
        runs = {"old": args.pair / "old", "old, noise 0": args.pair.with_name(args.pair.name + "_control") / "new",
                **spread_runs(args.pair, "old", args.noise), "new": args.pair / "new",
                **spread_runs(args.pair, "new", args.noise)}
    for term in ("loss", "l_align", "l_joint", "sigreg_h"):
        try:
            rows = {name: blocks(folder, term) for name, folder in runs.items()}
        except KeyError:                 # the other loss has this term
            continue
        print(f"{args.setup}, noise {args.noise:g}, {term}: the mean of each block of {BLOCK} steps")
        for name, values in rows.items():
            print(f"  {name:<14}" + "".join(f"{v:>10.4f}" for v in values))
        groups = [[v for name, v in rows.items() if name.startswith(g)] for g in ("old", "new")]
        if min(map(len, groups)) < 2:
            continue
        t = []
        for old, new in zip(*(list(zip(*g)) for g in groups)):
            error = math.sqrt(statistics.variance(old) / len(old) + statistics.variance(new) / len(new))
            t.append((statistics.mean(old) - statistics.mean(new)) / error)
        print(f"  old - new, over its standard error ({len(groups[0])} old and {len(groups[1])} new runs): "
              + ", ".join(f"{v:+.1f}" for v in t))


if __name__ == "__main__":
    main()
