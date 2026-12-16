"""cf#513, 2026-12-16: the step rate near step 300 and the peak GPU memory of a head, from the 2 files of head_sampler.sh
(the block of p2_head80_ah.sh). The CSV gets its rows in blocks of 8 KiB, so the rate uses the times of the writes.
    python3 head_rate.py <head<k>_rows.tsv> <head<k>_gpu.csv>
"""
import datetime
import sys

rows = [tuple(map(int, line.split())) for line in open(sys.argv[1]) if len(line.split()) == 2]
change = [(t, n - 1) for (t, n), (_, m) in zip(rows[1:], rows) if n != m]   # the times of the writes: (time, steps)
before = [c for c in change if c[1] < 300][-1:] or [(rows[0][0], 0)]
after = [c for c in change if c[1] >= 300][:1]
(t0, s0), (t1, s1) = before[0], after[0]
gpu = []
for line in open(sys.argv[2]):
    p = [x.strip() for x in line.split(",")]
    if len(p) == 4 and p[2].isdigit():
        t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
        gpu.append((t, int(p[1]), int(p[2]), int(p[3])))
to300 = [g for g in gpu if g[0] <= t1]
print(f"rate near step 300: {(s1 - s0) / (t1 - t0):.2f} steps/s (steps {s0} to {s1} of the CSV, {t1 - t0} s)")
print(f"peak GPU memory to step {s1}: {max(g[2] for g in to300)} of {gpu[0][3]} MiB; to now ({rows[-1][1] - 1} steps): "
      f"{max(g[2] for g in gpu)} MiB; GPU use mean {sum(g[1] for g in to300) / len(to300):.1f} % to step {s1}")
