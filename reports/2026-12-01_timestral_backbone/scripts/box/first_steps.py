"""The first steps of a run of cf#513 from its losses CSV: the NaN and inf count, the mean of sigreg_e,
sigreg_h, the loss and the l_ terms in windows of steps, the share of the steps with a mixup against
the binomial 95 % range of p = 0.3, and the check that the weighted parts give the loss column.
The l_ terms and their weights in the loss (train.py):
  - query tokens in blocks of 1 to 8 patches (round 3): one pooled term, 40 x l_align + rep_w x l_rep
    (--loss align), or 4 x l_joint (--loss contrastive);
  - horizons 1 to 4 (rounds 1 and 2): 10 x (l_align_d0 + .. + l_align_d3) + rep_w x l_rep, or
    l_joint_d0 + .. + l_joint_d3.
  - SIGReg: 1 x sigreg_e + 1 x sigreg_h.
    python3 first_steps.py <run>_losses.csv [last step, default 2000]
"""
import sys

import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
last = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
d = d[d.step <= last]
num = d.select_dtypes("number")
print(f"rows {len(d)}, steps {d.step.min()} to {d.step.max()}; NaN or inf values in any column: "
      f"{int((~np.isfinite(num.values)).sum())}")
terms = ([c for c in ("l_align", "l_joint") if c in d] + sorted(c for c in d if c.startswith("l_align_d"))
         + sorted(c for c in d if c.startswith("l_joint_d")) + [c for c in ("l_rep",) if c in d])
weight = {"l_align": 40.0, "l_joint": 4.0, "sigreg_e": 1.0, "sigreg_h": 1.0}
weight.update({c: 10.0 for c in terms if c.startswith("l_align_d")})
weight.update({c: 1.0 for c in terms if c.startswith("l_joint_d")})
width = {c: max(8, len(c) + 1) for c in terms}
print(f"step 1: loss {d.loss.iloc[0]:.3f}, sigreg_e {d.sigreg_e.iloc[0]:.3f}, sigreg_h {d.sigreg_h.iloc[0]:.3f}, "
      + ", ".join(f"{c} {d[c].iloc[0]:.4f}" for c in terms))
edges = [1, 11, 101, 251, 501, 1001, 1501, last + 1]
print(f"{'steps':>11} {'sigreg_e':>9} {'(min':>7} {'max)':>7} {'sigreg_h':>9} {'loss':>8} "
      + " ".join(f"{c:>{width[c]}}" for c in terms))
for lo, hi in zip(edges[:-1], edges[1:]):
    s = d[(d.step >= lo) & (d.step < hi)]
    if len(s):
        print(f"{lo:>5}-{hi - 1:>5} {s.sigreg_e.mean():9.3f} {s.sigreg_e.min():7.3f} {s.sigreg_e.max():7.3f} "
              f"{s.sigreg_h.mean():9.3f} {s.loss.mean():8.3f} " + " ".join(f"{s[c].mean():{width[c]}.4f}" for c in terms))
m, n = d.mixup_applied, len(d)
half = 1.96 * np.sqrt(0.3 * 0.7 / n)
print(f"mixup on {int(m.sum())} of {n} steps = {m.mean():.3f} (p = 0.3, binomial 95 % range {0.3 - half:.3f} to {0.3 + half:.3f})")
print(f"ema_tau {d.ema_tau.iloc[0]:.8f} at step 1, {d.ema_tau.iloc[-1]:.8f} at step {d.step.iloc[-1]}")
parts = {c: (d.rep_w if c == "l_rep" else weight[c]) * d[c] for c in terms + ["sigreg_e", "sigreg_h"]}
gap = (d.loss - sum(parts.values())).abs()
names = " + ".join(("rep_w" if c == "l_rep" else f"{weight[c]:g}") + f" x {c}" for c in parts)
print(f"loss = {names}: largest gap {gap.max():.2e} (step {int(d.step[gap.idxmax()])}), "
      f"largest relative gap {(gap / d.loss.abs()).max():.2e}; "
      f"{'the parts give the loss' if (gap / d.loss.abs()).max() < 1e-4 else 'THE PARTS DO NOT GIVE THE LOSS'}")
