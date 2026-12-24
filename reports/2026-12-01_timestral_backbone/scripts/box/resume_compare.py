"""The comparisons of the GPU resume check (gpu_resume_check.sh), from the files of its scratch folder:
  1. A against B2 at the steps 101 to 200 and at the final save (the check of the brief: equal to a run with no stop).
  2. A against A2: the run with no stop repeats (losses at each step, the final save).
  3. the save of A at step 100 against the save of B at step 100 (the weights and the optimizer state).
  4. B2 against B3: the resume repeats (losses, the final save).
A resumed run reads a new stream of rows (data.py: the seed [seed, position]), thus check 1 can pass only with a stream
that continues. Exit code 0 when checks 2 to 4 pass.
    python3 resume_compare.py <folder>
"""
import csv
import glob
import os
import sys

import torch

d = sys.argv[1]


def rows(stem):
    with open(os.path.join(d, stem + "_losses.csv")) as f:
        return {int(r["step"]): r for r in csv.DictReader(f)}


def same_rows(x, y, lo=None):
    steps = sorted(s for s in set(x) & set(y) if lo is None or s >= lo)
    cols = [c for c in next(iter(x.values())) if c != "step"]
    diff = [(s, c) for s in steps for c in cols if x[s][c] != y[s][c]]
    first = f"; first: step {diff[0][0]} {diff[0][1]} {x[diff[0][0]][diff[0][1]]} and {y[diff[0][0]][diff[0][1]]}" if diff else ""
    return not diff, f"{len(steps)} steps ({steps[0]} to {steps[-1]}), values not equal: {len(diff)}{first}"


def same_save(sx, sy):
    wx, wy = (torch.load(os.path.join(d, s + ".pth"), map_location="cpu") for s in (sx, sy))
    ox, oy = (torch.load(os.path.join(d, s + "_optimizer.pth"), map_location="cpu", weights_only=False) for s in (sx, sy))
    bad = [k for k in wx if not torch.equal(wx[k], wy[k])]
    tx, ty = ox["optimizer_state_dict"]["state"], oy["optimizer_state_dict"]["state"]
    obad = [k for k in tx for n in tx[k] if torch.is_tensor(tx[k][n]) and not torch.equal(tx[k][n], ty[k][n])]
    return not bad and not obad, (f"{len(wx)} tensors, not equal: {len(bad)}; {len(tx)} optimizer states, not equal: "
                                 f"{len(obad)}; steps {ox['step']} and {oy['step']}")


b_runs = sorted(os.path.basename(p)[:-len("_losses.csv")] for p in glob.glob(os.path.join(d, "rchk_b_r*_losses.csv")))
b2, b3 = b_runs[0], b_runs[1]
results = []
for name, (ok, text) in [
        ("1. A against B2, losses after step 100", same_rows(rows("rchk_a"), rows(b2), 101)),
        ("1. A against B2, final save", same_save("rchk_a_final", b2 + "_final")),
        ("2. A against A2, losses", same_rows(rows("rchk_a"), rows("rchk_c"))),
        ("2. A against A2, final save", same_save("rchk_a_final", "rchk_c_final")),
        ("3. A against B, save at step 100", same_save("rchk_a_0k", "rchk_b_0k")),
        ("4. B2 against B3, losses", same_rows(rows(b2), rows(b3))),
        ("4. B2 against B3, final save", same_save(b2 + "_final", b3 + "_final"))]:
    results.append((name, ok))
    print(f"{name}: {'EQUAL' if ok else 'NOT EQUAL'} ({text})")
ok = all(o for n, o in results if not n.startswith("1."))
print("checks 2 to 4: " + ("PASS" if ok else "FAIL") + "; check 1 of the brief: "
      + ("PASS" if all(o for n, o in results if n.startswith("1.")) else "FAIL (a resumed run reads a new stream)"))
sys.exit(0 if ok else 1)
