"""cf#513, 2026-12-20: the loss trend of the elisa trainer for the stop rule of the brief (a NaN or an inf in the loss, or a
loss that grows with no end). It prints the mean loss of each bin of BIN steps (the last 6 bins), the count of the loss
values that are not finite, and the last step.
    python3 loss_trend.py <losses CSV> [BIN=1000]
"""
import csv
import math
import sys

BIN = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
bins, bad, last = {}, 0, 0
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        try:
            step, loss = int(row["step"]), float(row["loss"])
        except (TypeError, ValueError):
            continue
        last = step
        if not math.isfinite(loss):
            bad += 1
            continue
        b = (step - 1) // BIN
        s, n = bins.get(b, (0.0, 0))
        bins[b] = (s + loss, n + 1)
text = ", ".join(f"{(b + 1) * BIN // 1000}k {s / n:.3f}" for b, (s, n) in sorted(bins.items())[-6:])
print(f"loss means of bins of {BIN} steps (bin end): {text}; not finite: {bad}; last step {last}")
