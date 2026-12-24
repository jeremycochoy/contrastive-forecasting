"""The first steps after the switch to the fast code (cf#513, run brief round 5), against the old curve: the losses
CSV of the resumed run (<run>_r<n>_losses.csv, the fast code) and the losses CSV of the old code before the switch.
It gives the NaN and inf count, the loss and its parts in windows of steps after the switch, the same values for the
last OLD steps of the old code (mean, std, 1 % and 99 % quantiles of the loss), the mixup share, and the check that
the weighted parts give the loss (the weights of first_steps.py of round 3: 40 x l_align + rep_w x l_rep, or
4 x l_joint, plus sigreg_e + sigreg_h).
    python3 resume_steps.py <old losses CSV> <new losses CSV> <switch step> [OLD steps, default 2000]
"""
import sys

import numpy as np
import pandas as pd

old = pd.read_csv(sys.argv[1])
new = pd.read_csv(sys.argv[2])
switch = int(sys.argv[3])
n_old = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
old = old[(old.step > switch - n_old) & (old.step <= switch)]
num = new.select_dtypes("number")
print(f"new code: rows {len(new)}, steps {new.step.min()} to {new.step.max()} (the first step after the save of step "
      f"{switch}: {new.step.min() == switch + 1}); NaN or inf values in any column: {int((~np.isfinite(num.values)).sum())}")
print(f"old code: the last {len(old)} steps before the switch, steps {old.step.min()} to {old.step.max()}")
terms = [c for c in ("l_align", "l_joint", "l_rep") if c in new] + ["sigreg_e", "sigreg_h"]
cols = ["loss"] + terms
w = max(10, *(len(c) + 1 for c in cols))
print(f"{'steps':>13} {'rows':>5} " + " ".join(f"{c:>{w}}" for c in cols))


def line(label, s):
    print(f"{label:>13} {len(s):>5} " + " ".join(f"{s[c].mean():>{w}.4f}" for c in cols))


line("old mean", old)
print(f"{'old std':>13} {len(old):>5} " + " ".join(f"{old[c].std():>{w}.4f}" for c in cols))
edges = [switch + 1, switch + 11, switch + 101, switch + 251, switch + 501, switch + 1001, switch + 2001]
for lo, hi in zip(edges[:-1], edges[1:]):
    s = new[(new.step >= lo) & (new.step < hi)]
    if len(s):
        line(f"{lo}-{min(hi - 1, int(s.step.max()))}", s)
q1, q99 = old.loss.quantile(0.01), old.loss.quantile(0.99)
inside = ((new.loss >= q1) & (new.loss <= q99)).mean()
m_new, m_old, sd_old = new.loss.mean(), old.loss.mean(), old.loss.std()
print(f"loss: old 1 % to 99 % range {q1:.3f} to {q99:.3f}; {inside:.1%} of the new steps inside it; mean of the new "
      f"steps {m_new:.3f} against the old mean {m_old:.3f} ({(m_new - m_old) / sd_old:+.2f} old std, the noise of one "
      f"step; std of the mean of the new steps {sd_old / np.sqrt(len(new)):.3f})")
half = 1.96 * np.sqrt(0.3 * 0.7 / len(new))
print(f"mixup on {int(new.mixup_applied.sum())} of {len(new)} new steps = {new.mixup_applied.mean():.3f} "
      f"(p = 0.3, binomial 95 % range {0.3 - half:.3f} to {0.3 + half:.3f})")
if "ema_tau" in new:
    print(f"ema_tau: old {old.ema_tau.iloc[-1]:.8f} at step {old.step.iloc[-1]}, new {new.ema_tau.iloc[0]:.8f} at step "
          f"{new.step.iloc[0]}")
weight = {"l_align": 40.0, "l_joint": 4.0, "sigreg_e": 1.0, "sigreg_h": 1.0}
parts = {c: (new.rep_w if c == "l_rep" else weight[c]) * new[c] for c in terms}
gap = (new.loss - sum(parts.values())).abs()
rel = (gap / new.loss.abs()).max()
print(f"loss = " + " + ".join(("rep_w" if c == "l_rep" else f"{weight[c]:g}") + f" x {c}" for c in parts)
      + f": largest relative gap {rel:.2e}; {'the parts give the loss' if rel < 1e-4 else 'THE PARTS DO NOT GIVE THE LOSS'}")
print(f"rows of the stream: old hf_rows_consumed {int(old.hf_rows_consumed.iloc[-1])} at step {old.step.iloc[-1]}, new "
      f"{int(new.hf_rows_consumed.iloc[0])} at step {new.step.iloc[0]} (step of rows "
      f"{int(new.hf_rows_consumed.iloc[1] - new.hf_rows_consumed.iloc[0]) if len(new) > 1 else 0})")
