"""cf#513, 2026-12-16: the first steps of a trainer, from the 3 files of train_sampler.sh and its train.log: the step rate
near step 300 (the times of the writes of the losses CSV), the peak GPU memory to step 300 and to the end of the samples,
the GPU use from step 100 to step 600 (with no data wait, the GPU is in use near 100 % of the time), the CPU use of the
trainer, and the lines of train.log.
    python3 first_steps.py <first_rows.tsv> <first_gpu.csv> <first_cpu.tsv> <train.log>
"""
import datetime
import re
import sys

rows = [tuple(map(int, line.split())) for line in open(sys.argv[1]) if len(line.split()) == 2]
change = [(t, n - 1) for (t, n), (_, m) in zip(rows[1:], rows) if n != m]   # (time of a write, steps in the CSV)


def at(step, after=True):
    got = [c for c in change if (c[1] >= step if after else c[1] < step)]
    return (got[0] if after else got[-1]) if got else None


gpu = []
for line in open(sys.argv[2]):
    p = [x.strip() for x in line.split(",")]
    if len(p) == 4 and p[2].isdigit():
        t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
        gpu.append((t, int(p[1]), int(p[2]), int(p[3])))
(t0, s0), (t1, s1) = at(300, after=False) or (rows[0][0], 0), at(300)
print(f"rate near step 300: {(s1 - s0) / (t1 - t0):.3f} steps/s, {(t1 - t0) / (s1 - s0) * 1000:.0f} ms a step "
      f"(steps {s0} to {s1} of the CSV, {t1 - t0} s)")
a, b = at(100), at(600) or change[-1]
if a and b and b[1] > a[1]:
    print(f"rate from step {a[1]} to step {b[1]}: {(b[1] - a[1]) / (b[0] - a[0]):.3f} steps/s")
    use = [g[1] for g in gpu if a[0] <= g[0] <= b[0]]
    print(f"GPU use from step {a[1]} to step {b[1]}: mean {sum(use) / len(use):.1f} %, {sum(u >= 90 for u in use)} of "
          f"{len(use)} samples at 90 % or more, lowest {min(use)} %")
    cpu = [float(line.split()[1]) for line in open(sys.argv[3]) if len(line.split()) == 2
           and a[0] <= int(line.split()[0]) <= b[0]]
    if cpu:
        print(f"CPU use of the trainer process from step {a[1]} to step {b[1]}: mean {sum(cpu) / len(cpu):.0f} % of one CPU")
print(f"peak GPU memory to step {s1}: {max(g[2] for g in gpu if g[0] <= t1)} of {gpu[0][3]} MiB; "
      f"to step {rows[-1][1] - 1}: {max(g[2] for g in gpu)} MiB")
for line in open(sys.argv[4]):
    if re.match(r"^(first batch|\[ *[0-9]+\]|timestral_|starts)", line) or "parameters" in line:
        print("train.log:", line.rstrip()[:200])
