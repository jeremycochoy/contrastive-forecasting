"""What gate 3 of the head speed round can see (cf#513, round 2: the audit of Sol). For each block of pair.txt (the 3
runs of each code), the difference of the 2 means, its Welch t, and the half width of its 95 % interval: a bias of
the new code smaller than this half width can stay hidden in that block.
    python3 gate3_bound.py results/head_speed/pair.txt
"""
import re
import sys

import numpy as np
from scipy import stats

LINE = re.compile(r"\s*(\d+-\d+)\s+([\d.]+)" + r"\s+(\S+)" * 5 + r"\s+old code")


def block_bound(old, new):
    """(the difference of the means, the Welch t, the half width of the 95 % interval) of 2 samples."""
    va, vb = old.var(ddof=1) / len(old), new.var(ddof=1) / len(new)
    df = (va + vb) ** 2 / (va ** 2 / (len(old) - 1) + vb ** 2 / (len(new) - 1))
    diff = new.mean() - old.mean()
    return diff, diff / np.sqrt(va + vb), stats.t.ppf(0.975, df) * np.sqrt(va + vb)


text = open(sys.argv[1]).read().split("## The same command")[0]
print("block       loss      new - old   Welch t   95 % half width   as a share of the loss")
widths = []
for line in text.splitlines():
    m = LINE.match(line)
    if m:
        loss, diffs = float(m.group(2)), [float(v) for v in m.groups()[2:]]
        diff, t, half = block_bound(np.array([0.0] + diffs[:2]), np.array(diffs[2:]))
        widths.append(half / loss)
        print(f"{m.group(1):>10}  {loss:.4f}  {diff:+.2e}   {t:+.2f}     {half:.1e}           {half / loss:.1e}")
print(f"the half width as a share of the loss: median {np.median(widths):.1e}, largest {max(widths):.1e}")
