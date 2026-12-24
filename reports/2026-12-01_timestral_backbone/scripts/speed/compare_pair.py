"""The 2 losses CSVs of run_pair.sh (#513, implement brief round 7): the old and the new code resume the same save.

The resume: the first step of each run follows the step of the save, and the 2 runs have the same Hub row position,
the same synthetic row count, the same mixup draws and the same EMA momentum at each step. The curves: the relative
difference of the loss and of each term at each step, and of their means over blocks of 50 steps. The noise of the
data is the reference: the relative standard deviation of the loss from one step to the next.

    python3 compare_pair.py <out folder of run_pair.sh> <save .pth>
"""
import csv
import statistics
import sys
from pathlib import Path

import torch

SAME = ("step", "hf_rows_consumed", "synth_rows_consumed", "mixup_applied", "ema_tau", "rep_w")
BLOCK = 50


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    out, save = Path(sys.argv[1]), sys.argv[2]
    state = torch.load(save[:-4] + "_optimizer.pth", map_location="cpu", weights_only=False)
    old, new = rows(out / "old" / "pair_losses.csv"), rows(out / "new" / "pair_losses.csv")
    n = min(len(old), len(new))
    old, new = old[:n], new[:n]
    print(f"{n} steps of each code from the save {Path(save).name}: step {state['step']}, Hub rows "
          f"{state['hf_rows_consumed']}, synthetic rows {state['synth_rows_consumed']}")
    print(f"first step: old {old[0]['step']}, new {new[0]['step']}. Hub rows after it: old {old[0]['hf_rows_consumed']}, "
          f"new {new[0]['hf_rows_consumed']}")
    for k in SAME:
        if k in old[0]:
            same = all(a[k] == b[k] for a, b in zip(old, new))
            print(f"  {k}: {'the same at each step' if same else 'DIFFERENT'}")
    terms = [k for k in old[0] if k not in SAME]
    rel = lambda a, b: abs(a - b) / max(abs(a), 1e-30)
    print(f"\n{'term':<10}{'step 1':>10}{'median':>10}{'largest':>10}{'block means, largest':>24}")
    for k in terms:
        a, b = [float(r[k]) for r in old], [float(r[k]) for r in new]
        steps = [rel(x, y) for x, y in zip(a, b)]
        blocks = [rel(statistics.mean(a[i:i + BLOCK]), statistics.mean(b[i:i + BLOCK]))
                  for i in range(0, n - BLOCK + 1, BLOCK)]
        print(f"{k:<10}{steps[0]:>10.1e}{statistics.median(steps):>10.1e}{max(steps):>10.1e}"
              f"{max(blocks) if blocks else float('nan'):>24.1e}")
    loss = [float(r["loss"]) for r in old]
    noise = statistics.stdev([y - x for x, y in zip(loss[:-1], loss[1:])]) / statistics.mean(loss)
    print(f"\nthe noise of the data: the loss moves by {noise:.1e} of its mean from one step to the next (old code)")
    print(f"block means of the loss ({BLOCK} steps): " + ", ".join(
        f"{statistics.mean(loss[i:i + BLOCK]):.4f}/{statistics.mean(float(r['loss']) for r in new[i:i + BLOCK]):.4f}"
        for i in range(0, n - BLOCK + 1, BLOCK)) + " (old/new)")


if __name__ == "__main__":
    main()
