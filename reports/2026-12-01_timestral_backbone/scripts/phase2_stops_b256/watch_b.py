"""cf#513, 2026-12-16: the divergence watch of Task B (run_phase2_stops_brief.md: "stop if it clearly diverge"). It reads
the losses CSV of the run (the elisa copy of the puller) and prints one line: the last step, the means of the loss in
blocks of 1,000 steps, and ALARM lines:
  - a NaN or an inf in the loss or in l_align.
  - a loss that grows with no end: the last 4 block means each above the one before, and the last block mean at least
    25 % above the lowest block mean of the run.
    python3 watch_b.py <losses CSV>
"""
import csv
import math
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("no rows"); sys.exit(0)
bad = [r["step"] for r in rows if not all(math.isfinite(float(r[k])) for k in ("loss", "l_align") if r.get(k) not in (None, ""))]
blocks = {}
for r in rows:
    b = (int(r["step"]) - 1) // 1000
    blocks.setdefault(b, []).append(float(r["loss"]))
full = [(b, sum(v) / len(v)) for b, v in sorted(blocks.items()) if len(v) == 1000 and all(math.isfinite(x) for x in v)]
last = int(rows[-1]["step"])
print(f"step {last}; block means (1,000 steps): " + ", ".join(f"{(b + 1)}k {m:.2f}" for b, m in full[-6:]))
if bad:
    print(f"ALARM: NaN or inf at {len(bad)} steps, the first at step {bad[0]}")
if len(full) >= 5:
    tail = [m for _, m in full[-5:]]
    low = min(m for _, m in full)
    if all(b > a for a, b in zip(tail, tail[1:])) and tail[-1] >= 1.25 * low:
        print(f"ALARM: the loss grows: the last 5 block means {', '.join(f'{m:.2f}' for m in tail)}, the lowest {low:.2f}")
