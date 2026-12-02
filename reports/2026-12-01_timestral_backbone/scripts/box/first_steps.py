"""The first steps of a run of cf#513 from its losses CSV: the NaN and inf count, the mean of sigreg_e,
sigreg_h, the loss, l_align_d0 and l_rep in windows of steps, and the share of the steps with a mixup
against the binomial 95 % range of p = 0.3.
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
print(f"step 1: loss {d.loss.iloc[0]:.3f}, sigreg_e {d.sigreg_e.iloc[0]:.3f}, sigreg_h {d.sigreg_h.iloc[0]:.3f}, "
      f"l_align_d0 {d.l_align_d0.iloc[0]:.4f}, l_rep {d.l_rep.iloc[0]:.4f}")
edges = [1, 11, 101, 251, 501, 1001, 1501, last + 1]
print(f"{'steps':>11} {'sigreg_e':>9} {'(min':>7} {'max)':>7} {'sigreg_h':>9} {'loss':>8} {'l_align_d0':>11} {'l_rep':>8}")
for lo, hi in zip(edges[:-1], edges[1:]):
    s = d[(d.step >= lo) & (d.step < hi)]
    if len(s):
        print(f"{lo:>5}-{hi - 1:>5} {s.sigreg_e.mean():9.3f} {s.sigreg_e.min():7.3f} {s.sigreg_e.max():7.3f} "
              f"{s.sigreg_h.mean():9.3f} {s.loss.mean():8.3f} {s.l_align_d0.mean():11.4f} {s.l_rep.mean():8.4f}")
m, n = d.mixup_applied, len(d)
half = 1.96 * np.sqrt(0.3 * 0.7 / n)
print(f"mixup on {int(m.sum())} of {n} steps = {m.mean():.3f} (p = 0.3, binomial 95 % range {0.3 - half:.3f} to {0.3 + half:.3f})")
print(f"ema_tau {d.ema_tau.iloc[0]:.8f} at step 1, {d.ema_tau.iloc[-1]:.8f} at step {d.step.iloc[-1]}")
