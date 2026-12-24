"""cf#513, 2026-12-21 (run_small_elisa_brief.md: "A failed chunk of the stream draws a new chunk: record each redraw with its
steps"): the chunk redraws of a trainer, from its train.log. Each line "[data] a chunk failed, retry n/3" is one redraw
(StreamingPool.take of data.py retries with submit(): a new chunk of the same family). The step of a redraw is between the
log lines of the steps before and after it (train.py writes a line each 200 steps). It prints one line.
    python3 redraws.py <train.log>
"""
import re
import sys

groups, last, pending = [], 0, 0
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"^\[ *(\d+)\]", line)
    if m:
        step = int(m.group(1))
        if pending:
            groups.append((last, step, pending))
            pending = 0
        last = step
    elif "a chunk failed, retry" in line:
        pending += 1
if pending:
    groups.append((last, None, pending))
total = sum(g[2] for g in groups)
if not total:
    print("Chunk redraws of the stream: none.")
else:
    parts = [f"{n} between steps {a:,} and {b:,}" if b is not None else f"{n} after step {a:,}" for a, b, n in groups]
    print(f"Chunk redraws of the stream: {total} ({', '.join(parts)}). Each redraw reads a new chunk of the same family.")
