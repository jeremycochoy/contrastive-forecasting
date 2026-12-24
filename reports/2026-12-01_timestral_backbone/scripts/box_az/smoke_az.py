# cf#513, 2026-12-22: smoke_ax.py of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
"""cf#513, 2026-12-22 (run_ablation_brief.md): the verdict of the smoke test of one row from its log (smoke_box.sh) and its losses CSV:
PASS when the trainer gave 20 rows with no crash (rc 143: the SIGTERM at 20 rows, or rc 0), each loss of the 20 rows is finite, and
the log has the model line and the first batch line. One line: "row <row> <run>: PASS|FAIL: ...".
    python3 smoke_az.py <row> <run> <smoke log> <losses CSV>
"""
import csv
import math
import re
import sys

row, run, logf, csvf = sys.argv[1:]
text = open(logf).read()
m = re.search(r"smoke: rows (\d+) rc (\d+) peak (\S+) MiB", text)
rows, rc, peak = (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (0, -1, "?")
try:
    losses = [float(r["loss"]) for r in csv.DictReader(open(csvf))]
except OSError:
    losses = []
finite = bool(losses) and all(math.isfinite(x) for x in losses[:20])
model = re.search(r"(\d[\d,]*) parameters, \d+ steps of (.*?) rows of (\d+) values, loss (\w+)", text)
first = re.search(r"first batch: (.*)", text)
ok = rows >= 20 and rc in (0, 143) and finite and model is not None and first is not None
why = [] if ok else [w for w, bad in (("fewer than 20 rows", rows < 20), (f"exit code {rc}", rc not in (0, 143)),
                                       ("a loss that is not finite", not finite), ("no model line", model is None),
                                       ("no first batch line", first is None)) if bad]
loss_txt = f"loss step 1 {losses[0]:.4f}, step 20 {losses[19]:.4f}" if len(losses) >= 20 else f"{len(losses)} losses"
print(f"row {row} {run}: {'PASS' if ok else 'FAIL'}: {rows} rows, rc {rc}, {loss_txt}, peak {peak} MiB"
      + (f", {model.group(1)} parameters, {model.group(2)} rows of {model.group(3)} values, loss {model.group(4)}" if model else "")
      + (f"; first batch: {first.group(1)}" if first else "") + (f"; FAIL: {', '.join(why)}" if why else ""))
