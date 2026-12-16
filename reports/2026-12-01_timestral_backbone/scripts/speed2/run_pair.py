"""Gate 3 of the second speed round (#513): the old and the new code resume one save and train some steps with the flags of
the setup, as scripts/speed/run_pair.sh of the last round. scripts/speed/compare_pair.py compares the 2 losses CSVs.

A third run is the control: the old code from the same save, with each weight times 1 + e, e a random error of the size of
the float32 rounding (1e-7). Its CSV is in <out>_control/new, next to a link to the CSV of the old code. The steps of 2 runs
move apart from any such error, thus the control gives the size of this effect.

    python3 run_pair.py --work /workspace/speed --old base --new c5 --setup align --steps 300 --out out/pair/align
    python3 ../speed/compare_pair.py out/pair/align saves/align_120k.pth
    python3 ../speed/compare_pair.py out/pair/align_control saves/align_120k.pth
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

import setups


def noisy_save(save, folder, seed=0, noise=1e-7):
    """A copy of a save (the weights and the training state) with a random relative error of the size `noise` in each
    weight."""
    g, state = torch.Generator().manual_seed(seed), torch.load(save, map_location="cpu")
    for v in state.values():
        if v.is_floating_point():
            v.copy_(v.double() * (1 + noise * torch.randn(v.shape, generator=g, dtype=torch.float64)))
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / save.name
    torch.save(state, out)
    shutil.copy(f"{str(save)[:-4]}_optimizer.pth", f"{str(out)[:-4]}_optimizer.pth")
    return out


def one(args, code, save, out):
    c, spec = setups.load_code(args.work / "code" / code), setups.SETUPS[args.setup]
    if "batches" in spec:
        setups.cycle_batches(c, args.work / spec["batches"])
    start = torch.load(f"{save[:-4]}_optimizer.pth", map_location="cpu", weights_only=False)["step"]
    c.train.main(spec["flags"].split() + ["--steps", str(start + args.steps), "--resume", save, "--save-every",
                                          "1000000000", "--save-at", "", "--log-every", "50", "--save-dir", out,
                                          "--run-name", "pair"])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, default=Path("/workspace/speed"))
    p.add_argument("--old", default="base")
    p.add_argument("--new", required=True)
    p.add_argument("--setup", required=True, choices=setups.SETUPS)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--one", nargs=3, metavar=("CODE", "SAVE", "FOLDER"), help="the work of one process")
    args = p.parse_args()
    if args.one:
        return one(args, *args.one)
    save = args.work / setups.SETUPS[args.setup]["save"]
    control = args.out.with_name(args.out.name + "_control")
    for folder in (args.out, control):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    runs = ((args.old, save, args.out / "old"), (args.new, save, args.out / "new"),
            (args.old, noisy_save(save, control / "save"), control / "new"))
    for code, start, folder in runs:
        with open(f"{folder}.log", "w") as log:
            subprocess.run([sys.executable, __file__, "--one", code, str(start), str(folder)] + sys.argv[1:], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        for f in folder.glob("*.pth"):       # the last save of the run
            f.unlink()
        rate = [line for line in open(f"{folder}.log") if "steps/s" in line][-1].split()
        print(f"{args.setup}, {folder.relative_to(args.out.parent)}: {rate[rate.index('steps/s') - 1]} steps/s", flush=True)
    shutil.rmtree(control / "save")
    os.symlink(args.out.resolve() / "old", control / "old")


if __name__ == "__main__":
    main()
