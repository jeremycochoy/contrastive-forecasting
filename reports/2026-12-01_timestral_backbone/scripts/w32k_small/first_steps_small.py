"""cf#513, 2026-12-21 (run_small_elisa_brief.md): the 3 numbers of the first 600 steps of a small trainer, with
first_steps.py of w32k_c_rep1c (the rate, the GPU use, the peak GPU memory): the data wait of data_wait.tsv (the seconds of
next(batches) over the wall time, steps 100 to 600), and the Hub read rate of net.tsv (the trainer and the link).
    python3 first_steps_small.py <run folder>
"""
import subprocess
import sys
from pathlib import Path

R = Path(sys.argv[1])
L = R / "logs"
out = subprocess.run([sys.executable, "/home/jupyter/cf_runs/cf-513/w32k_c_rep1c/first_steps.py", L / "first_rows.tsv",
                      L / "first_gpu.csv", L / "first_cpu.tsv", L / "train.log"], capture_output=True, text=True)
print(out.stdout + out.stderr, end="")
dw = [tuple(map(float, line.split())) for line in open(L / "data_wait.tsv") if len(line.split()) == 4]
part = [r for r in dw if 100 < r[1] <= 600]
if part:
    wait, wall = sum(r[2] for r in part), sum(r[3] for r in part)
    print(f"data wait from step {int(part[0][1]) - 100} to step {int(part[-1][1])} (data_wait.tsv): {wait:.1f} s of "
          f"{wall:.1f} s = {100 * wait / wall:.1f} % of the step time")
net = [line.split() for line in open(L / "net.tsv")]
dev = next((x[-1] for x in net if x and x[0] == "#"), "the link")
rows = [tuple(map(int, x)) for x in net if len(x) == 4 and x[0] != "#"]
change = [r for r, q in zip(rows[1:], rows) if r[3] != q[3]]
a = next((r for r in change if r[3] - 1 >= 100), None)
b = next((r for r in change if r[3] - 1 >= 600), change[-1] if change else None)
if a and b and b[0] > a[0] and b[3] > a[3]:
    dt, steps = b[0] - a[0], b[3] - a[3]
    print(f"Hub read of the trainer from step {a[3] - 1} to step {b[3] - 1} ({dt} s): {(b[1] - a[1]) / dt / 1e6:.2f} MB/s, "
          f"{(b[1] - a[1]) / steps / 1e6:.1f} MB a step; link of elisa ({dev}, all processes): "
          f"{(b[2] - a[2]) / dt / 1e6:.2f} MB/s received")
