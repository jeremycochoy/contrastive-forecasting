"""cf#513, 2026-12-20: the Hub read rate of the elisa trainer, from logs/net.tsv of net_sampler.sh (each 10 s: unix time,
rchar of the trainer process, rx_bytes of the elisa link, lines of the losses CSV). It prints the MB/s of the trainer and of
the link from step A to step B, and the MB of a step of the trainer. The CSV gets its rows in blocks, so the steps come from
the times of the writes.
    python3 read_rate.py <net.tsv> [A=100] [B=600]
"""
import sys

rows = [tuple(map(int, line.split())) for line in open(sys.argv[1]) if len(line.split()) == 4]
A = int(sys.argv[2]) if len(sys.argv) > 2 else 100
B = int(sys.argv[3]) if len(sys.argv) > 3 else 600
change = [r for r, q in zip(rows[1:], rows) if r[3] != q[3]]   # the samples right after a write of the CSV
a = next(r for r in change if r[3] - 1 >= A)
b = next((r for r in change if r[3] - 1 >= B), change[-1])
dt, steps = b[0] - a[0], b[3] - a[3]
print(f"Hub read of the trainer from step {a[3] - 1} to step {b[3] - 1} ({dt} s): {(b[1] - a[1]) / dt / 1e6:.2f} MB/s, "
      f"{(b[1] - a[1]) / steps / 1e6:.1f} MB a step")
print(f"link of elisa (enp37s0f1, all processes) in the same time: {(b[2] - a[2]) / dt / 1e6:.2f} MB/s received")
