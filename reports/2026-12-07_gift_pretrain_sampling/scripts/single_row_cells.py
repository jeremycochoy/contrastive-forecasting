"""The rows alone in their BLAST cell, by source, and the rows of each cell size class.

    python single_row_cells.py <folder with blast_cells.npz and job.json>
"""
import collections
import json
import sys

import numpy as np

folder = sys.argv[1]
with np.load(f"{folder}/blast_cells.npz", allow_pickle=False) as z:
    cells = z["cells"]
names = [name for name, _ in json.load(open(f"{folder}/job.json"))["sources"]]
rows = dict(json.load(open(f"{folder}/job.json"))["sources"])
source_of = np.repeat(np.arange(len(names)), [rows[n] for n in names])
assert len(source_of) == len(cells)
counts = np.bincount(cells[cells >= 0], minlength=10000)
alone = np.isin(cells, np.flatnonzero(counts == 1))
print(f"cells with one row: {int((counts == 1).sum())}")
for name, n in collections.Counter(names[i] for i in source_of[alone]).most_common():
    print(f"  {name}: {n}")
sizes = counts[cells[cells >= 0]]
for low, high in [(1, 1), (2, 9), (10, 99), (100, 999), (1000, 9999), (10000, None)]:
    in_class = (sizes >= low) & (sizes <= (high or sizes.max()))
    print(f"rows in cells of {low} to {high or 'more'} rows: {int(in_class.sum()):,}")
