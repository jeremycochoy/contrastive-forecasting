"""The terms of 2 runs of cf#513 at the same steps: timestral_w4096_tau03_cw1 (weights 1 / 0.025 / 0.25) against
timestral_w4096_tau03_sigrege01 (weights 4 / 0.1 / 1). The loss of the first run is 1/4 of the loss of the second at
equal terms, and AdamW does not see a loss scale (its eps aside), so both runs can follow the same path. The script
prints l_joint, sigreg_e and sigreg_h of both runs at some steps, and for each block of 1,000 common steps the median
and the largest relative difference of l_joint.
    python3 same_steps.py <losses CSV of run A> <losses CSV of run B>
"""
import csv
import statistics
import sys

a = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[1]))}
b = {int(r["step"]): r for r in csv.DictReader(open(sys.argv[2]))}
common = sorted(set(a) & set(b))
print(f"A: {sys.argv[1]}\nB: {sys.argv[2]}\ncommon steps: {len(common)} ({common[0]} to {common[-1]})")
print("step | l_joint A / B | sigreg_e A / B | sigreg_h A / B | 4 x loss A / loss B")
for s in common:
    if s in (1, 2, 3, 10, 100, 200, 400, 1000) or s % 1000 == 0 or s == common[-1]:
        x, y = a[s], b[s]
        print(f"{s:6d} | {float(x['l_joint']):.5f} / {float(y['l_joint']):.5f} | {float(x['sigreg_e']):.4f} / "
              f"{float(y['sigreg_e']):.4f} | {float(x['sigreg_h']):.5f} / {float(y['sigreg_h']):.5f} | "
              f"{4 * float(x['loss']):.4f} / {float(y['loss']):.4f}")
print("block of steps | median and largest |l_joint A - l_joint B| / l_joint B")
for lo in range(1, common[-1] + 1, 1000):
    rel = [abs(float(a[s]["l_joint"]) - float(b[s]["l_joint"])) / float(b[s]["l_joint"])
           for s in common if lo <= s < lo + 1000]
    if rel:
        print(f"{lo:6d}-{min(lo + 999, common[-1]):<6d} | {statistics.median(rel):.2e} {max(rel):.2e}")
