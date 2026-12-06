"""The default numbers do not change with the code of round 8 of #513 (--representation-pair, l_floor, gap_negatives).

Each recipe of tests/test_numbers.py trains its 3 steps on the CPU, with the old code and with the new code, each in
its own process. The script compares: each column of the old losses CSV with the same column of the new CSV, as text,
and the final save (the weights and the AdamW state) bit for bit. The new code can add columns.

    python3 default_bits.py --old <code folder> --new <code folder> --out default_bits.txt
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

TRAIN = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/tests"]
import torch
import test_numbers as N
import train
torch.set_num_threads(1)
train.main(N.RECIPES[sys.argv[2]] + N.SMALL + ["--save-dir", sys.argv[3]])
"""
RECIPES = ("align", "contrastive", "values", "additions", "timestral_align", "timestral_contrastive")


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def same_state(a, b):
    """True when 2 nested states (dicts, lists, tensors, numbers) are equal bit for bit."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return a == b


def compare(old, new):
    """One line of the check of a recipe."""
    rows_old, rows_new = read_csv(old / "t_losses.csv"), read_csv(new / "t_losses.csv")
    added = [k for k in rows_new[0] if k not in rows_old[0]]
    text = len(rows_old) == len(rows_new) and all(o[k] == n[k] for o, n in zip(rows_old, rows_new) for k in o)
    weights = same_state(torch.load(old / "t_final.pth"), torch.load(new / "t_final.pth"))
    opt = [torch.load(d / "t_final_optimizer.pth", weights_only=False) for d in (old, new)]
    adam = same_state(opt[0]["optimizer_state_dict"], opt[1]["optimizer_state_dict"])
    return (f"{len(rows_old)} rows, {len(rows_old[0])} old columns equal as text: {text}; weights equal: {weights}; "
            f"AdamW state equal: {adam}; new columns: {', '.join(added) or 'none'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    lines = [f"old code: {args.old}", f"new code: {args.new}"]
    with tempfile.TemporaryDirectory() as tmp:
        for recipe in RECIPES:
            folders = []
            for name, code in (("old", args.old), ("new", args.new)):
                folder = Path(tmp) / recipe / name
                folder.mkdir(parents=True)
                subprocess.run([sys.executable, "-c", TRAIN, str(Path(code).resolve()), recipe, str(folder)],
                               check=True, capture_output=True)
                folders.append(folder)
            lines.append(f"{recipe}: {compare(*folders)}")
            print(lines[-1], flush=True)
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
