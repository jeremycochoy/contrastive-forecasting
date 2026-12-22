# cf#513, 2026-12-22: loss_up_ax.py of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
"""cf#513, 2026-12-22 (the stop rule of the orchestrator for the ablation rows, about 15:0x UTC): "a slow rise of the loss gives a
message only, with no automatic stop [...] If a row passes +25 % over its lowest 1k block, send me one line with its loss terms."
It reads the losses CSV of a run (the elisa copy of the puller) and prints one line: the level (the count of +25 % steps of the mean
of the loss in the last full block of 1,000 steps over the lowest full block, 0 below +25 %), the 2 blocks, and the means of the loss
terms in the lowest block and in the last block.
    python3 loss_up_az.py <losses CSV>
"""
import csv
import math
import sys

SKIP = {"step", "hf_rows_consumed", "synth_rows_consumed", "mixup_applied", "ema_tau", "rep_w", "k_f", "k_h", "negatives_f",
        "negatives_h"}
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("LEVEL 0 no rows")
    sys.exit(0)
terms = [k for k in rows[0] if k not in SKIP]
blocks = {}
for r in rows:
    blocks.setdefault((int(r["step"]) - 1) // 1000, []).append(r)


def mean(block, key):
    v = [float(r[key]) for r in block if r.get(key) not in (None, "")]
    return sum(v) / len(v) if v else float("nan")


full = [(b, rs) for b, rs in sorted(blocks.items()) if len(rs) == 1000 and all(math.isfinite(float(r["loss"])) for r in rs)]
if not full:
    print(f"LEVEL 0 step {rows[-1]['step']}: no full block of 1,000 steps")
    sys.exit(0)
low_b, low_rs = min(full, key=lambda x: mean(x[1], "loss"))
last_b, last_rs = full[-1]
low, last = mean(low_rs, "loss"), mean(last_rs, "loss")
ratio = last / low if low > 0 else float("nan")
level = int((ratio - 1) / 0.25 + 1e-9) if math.isfinite(ratio) and ratio >= 1.25 else 0
parts = ", ".join(f"{k} {mean(low_rs, k):.4g} -> {mean(last_rs, k):.4g}" for k in terms)
print(f"LEVEL {level} step {rows[-1]['step']}: the loss of the block {last_b + 1}k {last:.3f} is {100 * (ratio - 1):+.1f} % over the "
      f"lowest block {low_b + 1}k {low:.3f}; the terms (lowest block -> last block): {parts}")
