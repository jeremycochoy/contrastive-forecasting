"""Compare 2 files of batch_dump.py: for each batch and each array, the rows that differ, the largest absolute
difference, and the largest difference relative to the scale of the row.
    python3 batch_compare.py <a.npz> <b.npz>
"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for key in sorted(a.files):
    x, y = a[key], b[key]
    if x.shape != y.shape:
        print(f"{key}: shapes {x.shape} and {y.shape}")
        continue
    same = (x == y) | (np.isnan(x) & np.isnan(y)) if x.dtype.kind == "f" else (x == y)
    rows = np.where(~same.reshape(len(x), -1).all(axis=1))[0] if x.ndim > 1 else np.where(~same)[0]
    if len(rows) == 0:
        print(f"{key}: equal, shape {x.shape}")
        continue
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    line = f"{key}: {len(rows)} of {len(x)} rows differ (rows {rows[:12].tolist()}{' ...' if len(rows) > 12 else ''})"
    if x.ndim > 1:
        per_row = np.nanmax(d.reshape(len(x), -1)[rows], axis=1)
        scale = np.nanmax(np.abs(x.astype(np.float64)).reshape(len(x), -1)[rows], axis=1)
        frac = (~same.reshape(len(x), -1)[rows]).mean(axis=1)
        line += (f"; largest difference {np.nanmax(per_row):.3g}, largest relative to the row scale "
                 f"{np.nanmax(per_row / np.maximum(scale, 1e-30)):.3g}; values that differ in those rows: "
                 f"{frac.min():.4f} to {frac.max():.4f}")
    else:
        line += f"; values {x[rows][:6].tolist()} and {y[rows][:6].tolist()}"
    print(line)
