"""Compare the short-term rows of 2 all_results.csv of one head (cf#513: --decode b4 and --decode
advance). For a horizon of 4 patches or less, the 2 decodes give the same forecast, so these rows
must be equal. It prints the count of the short rows in each file, the count of the rows that are
equal as text, and the largest relative difference of a value.
    python3 short_rows_check.py <b4 all_results.csv> <advance all_results.csv>
"""
import csv
import sys


def rows(path):
    with open(path) as f:
        r = list(csv.reader(f))
    return r[0], {row[0]: row for row in r[1:] if row[0].endswith("/short")}


head_a, a = rows(sys.argv[1])
head_b, b = rows(sys.argv[2])
assert head_a == head_b, "the 2 files have other columns"
same = sum(a[k] == b.get(k) for k in a)
worst, where = 0.0, ""
for k in sorted(set(a) & set(b)):
    for col, x, y in zip(head_a[2:], a[k][2:], b[k][2:]):
        try:
            x, y = float(x), float(y)
        except ValueError:
            continue
        d = abs(x - y) / max(abs(x), abs(y), 1e-30)
        if d > worst:
            worst, where = d, f"{k} {col}"
print(f"short rows: {len(a)} (b4), {len(b)} (advance), {len(set(a) & set(b))} in both; equal as text: {same}; "
      f"largest relative difference {worst:.3g}{' at ' + where if where else ''}")
