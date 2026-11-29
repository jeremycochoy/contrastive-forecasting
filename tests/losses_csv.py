"""Compare the losses CSV of a run with the one of a base commit.

Two kinds of columns differ from an older commit by design, and
:func:`rows_to_compare` leaves them out:

- Since #440, q_random pairs its rows by a cyclic shift in place of a random
  permutation, so the r2_random column of a run differs from the one of an
  older commit. The training does not: q_random takes the same draw of the
  global random stream as before (torch.randperm), so every other column
  stays bit for bit.
- A run with --train-rollout-depth writes the unweighted copy of each term
  at each depth (``l_pred_d<j>``, ``l_align_d<j>``, ``l_joint_d<j>``) as the
  last columns. An older commit has no such column.

A third kind differs in the last digits, and :func:`assert_same_losses`
compares it within a tolerance:

- Since #477, dim_usage sums the cos² of all pairs on the smaller Gram
  matrix. So a ``u_*`` column differs from an older commit by about 1e-6 of
  its value.
"""
import csv
import io
import math
import re
from pathlib import Path

# The columns that the pairing of q_random sets.
Q_RANDOM_COLUMNS = ("r2_random",)
# The columns of the term copies at each rollout depth.
TERM_DEPTH_COLUMN = re.compile(r"l_(pred|align|joint)_d\d+$")


# The columns of dim_usage, and the relative difference that #477 can make.
DIM_USAGE_COLUMN = re.compile(r"u_")
DIM_USAGE_TOLERANCE = 1e-5


def all_rows(source):
    """The rows of a losses CSV (a path or its bytes), header first."""
    text = (Path(source).read_text() if isinstance(source, (str, Path))
            else source.decode())
    return list(csv.reader(io.StringIO(text)))


def same_value(name, new, old):
    """A cell of a u_* column agrees within the tolerance, any other cell is
    the same text."""
    if new == old or not DIM_USAGE_COLUMN.match(name) or not (new and old):
        return new == old
    return math.isclose(float(new), float(old), rel_tol=DIM_USAGE_TOLERANCE)


def assert_same_losses(new, old):
    """The rows of two losses CSVs (header first) are the same, but for the
    last digits of the u_* columns."""
    assert new[0] == old[0], ("header", new[0], old[0])
    assert len(new) == len(old), ("rows", len(new), len(old))
    for step, (new_row, old_row) in enumerate(zip(new[1:], old[1:]), 1):
        assert len(new_row) == len(old_row) == len(new[0]), ("cells", step)
        for name, a, b in zip(new[0], new_row, old_row):
            assert same_value(name, a, b), (step, name, a, b)


def rows_to_compare(source):
    """The rows of a losses CSV (a path or its bytes), header first, without
    the columns of q_random and the columns of the term copies."""
    rows = all_rows(source)
    drop = {i for i, name in enumerate(rows[0])
            if name in Q_RANDOM_COLUMNS or TERM_DEPTH_COLUMN.match(name)}
    return [[v for i, v in enumerate(row) if i not in drop] for row in rows]
