"""The smoke runs of round 4 (query tokens in blocks of 1 to 8 patches, one pooled loss term) against the stopped runs
(blocks of 1 to 4 patches, one term for each place in a block), at the same steps: the NaN and inf count, the pooled
term at its weight against the sum of the 4 old terms at their weights, sigreg_e and the loss. The old terms: 10 x
(l_align_d0 + .. + l_align_d3) for --loss align (run 1), l_joint_d0 + .. + l_joint_d3 for --loss contrastive (run 2).
    python3 smoke_compare.py <new align CSV> <new contrastive CSV> <old run 1 CSV> <old run 2 CSV> [last step]
"""
import sys

import numpy as np
import pandas as pd

new_align, new_joint, old_align, old_joint = (pd.read_csv(p) for p in sys.argv[1:5])
last = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
EDGES = [1, 11, 101, 251, 501, 1001, 1501, 1901, last + 1]
CASES = {"align": (new_align, old_align, lambda d: 40 * d.l_align, lambda d: 10 * d.filter(like="l_align_d").sum(axis=1),
                   "40 x l_align", "10 x sum of l_align_d0..d3"),
         "contrastive": (new_joint, old_joint, lambda d: 4 * d.l_joint, lambda d: d.filter(like="l_joint_d").sum(axis=1),
                         "4 x l_joint", "sum of l_joint_d0..d3")}
for name, (new, old, pooled, terms, new_label, old_label) in CASES.items():
    new, old = new[new.step <= last], old[old.step <= last]
    bad = int((~np.isfinite(new.select_dtypes("number").values)).sum())
    print(f"--loss {name}: new rows {len(new)} (steps {new.step.min()} to {new.step.max()}), NaN or inf values: {bad}")
    print(f"  new term: {new_label}. old term: {old_label}")
    print(f"{'steps':>11} {'new term':>9} {'old term':>9} {'ratio':>6} {'new sigreg_e':>13} {'old sigreg_e':>13} "
          f"{'new loss':>9} {'old loss':>9}")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        a, b = new[(new.step >= lo) & (new.step < hi)], old[(old.step >= lo) & (old.step < hi)]
        if len(a) and len(b):
            print(f"{lo:>5}-{hi - 1:>5} {pooled(a).mean():9.3f} {terms(b).mean():9.3f} "
                  f"{pooled(a).mean() / terms(b).mean():6.3f} {a.sigreg_e.mean():13.3f} {b.sigreg_e.mean():13.3f} "
                  f"{a.loss.mean():9.3f} {b.loss.mean():9.3f}")
    end_new, end_old = new[new.step == last], old[old.step == last]
    if len(end_new) and len(end_old):
        print(f"  step {last}: sigreg_e new {end_new.sigreg_e.iloc[0]:.3f}, old {end_old.sigreg_e.iloc[0]:.3f}")
