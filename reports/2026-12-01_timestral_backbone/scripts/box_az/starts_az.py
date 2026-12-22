"""cf#513, 2026-12-22 (run_ablation_brief.md, cf-513az): the table of the trainer starts of cf-513az for the PR comment and the
message to the orchestrator. The source: the TRAINER START lines of logs/events.log (start_az.sh: the rate from step ~115 to step
600, the data wait = 100 % minus the mean GPU use, the peak GPU memory of the first 600 steps) and the newest step line of each
train.log on the box (its rate, and the hour of the 80k save at that rate). The brief: "Measure the first 600 steps of each
trainer: steps a second, data wait, peak."
    python3 starts_az.py [--md]    (--md: a Markdown table, else one line for each run)
"""
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_az"
BOX, PORT = "root@173.33.226.238", "22789"
O = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
     "-o", "LogLevel=ERROR"]
rows = {}
for ln in open(f"{W}/rows_az.tsv"):
    if ln.startswith("#") or not ln.strip():
        continue
    row, suf, ref, change = ln.rstrip("\n").split("\t")[:4]
    rows[suf] = (row, ref, change)
starts = {}
for ln in open(f"{W}/logs/events.log"):
    m = re.match(r"(\S+) TRAINER START (\S+) on cf-513az GPU (\d+): (.*)", ln)
    if not m:
        continue
    t, run, g, rest = m.groups()
    rate = re.search(r"rate from step \d+ to step \d+: ([0-9.]+) steps/s", rest)
    wait = re.search(r"data wait from the GPU use: about (\d+) %", rest)
    peak = re.search(r"peak GPU memory to step \d+: (\d+) of", rest)
    starts[run] = dict(t=t, g=int(g), rate=rate and float(rate.group(1)), wait=wait and int(wait.group(1)),
                       peak=peak and int(peak.group(1)))
if not starts:
    sys.exit("no TRAINER START line of cf-513az")
cmd = "; ".join(f"echo \"{r} $(grep -E '^\\[ *[0-9]+\\] loss=' /workspace/cf513/{r}/logs/train.log | tail -n 1)\"" for r in starts)
out = subprocess.run(["timeout", "60", "ssh", "-n", *O, "-p", PORT, BOX, cmd], capture_output=True, text=True).stdout
now = datetime.now(timezone.utc)
for ln in out.splitlines():
    r, _, last = ln.partition(" ")
    m = re.search(r"\[ *(\d+)\] .* ([0-9.]+) steps/s", last)
    if r in starts and m:
        step, sps = int(m.group(1)), float(m.group(2))
        starts[r].update(step=step, sps=sps, end=(now + timedelta(seconds=(80000 - step) / sps)).strftime("%H:%M"))
md = "--md" in sys.argv
if md:
    print("| Row | Change | GPU | Steps/s (115-600) | Data wait | Peak (MiB) | Steps/s now | 80k near (UTC) |")
    print("|---|---|---|---|---|---|---|---|")
for run, s in sorted(starts.items(), key=lambda x: x[1]["g"]):
    suf = next((k for k in rows if run.endswith(k)), "?")
    row, ref, change = rows.get(suf, ("?", "?", "?"))
    change = change.replace(" -rep-positive", ", no --rep-positive")
    cells = [row, f"`{change}`", str(s["g"]), f"{s['rate']:.2f}" if s["rate"] else "?", f"{s['wait']} %" if s["wait"] is not None else "?",
             f"{s['peak']:,}" if s["peak"] else "?", f"{s.get('sps', 0):.2f}" if s.get("sps") else "?", s.get("end", "?")]
    print("| " + " | ".join(cells) + " |" if md else f"row {row} ({change}) GPU {s['g']}: {cells[3]} steps/s, data wait {cells[4]}, "
          f"peak {cells[5]} MiB; now {cells[6]} steps/s at step {s.get('step', '?')}, 80k near {cells[7]} UTC")
