"""cf#513, 2026-12-23 (run_ablation_brief.md): the BUSY_INIT of a new start of the dispatcher of cf-513ba, from the lines of
busy_now_ba.sh ("<gpu> <cwd> <cmdline>" of the first process of each GPU, or "<gpu> -"). It prints the BUSY_INIT value on stdout
and one line for each GPU on stderr.
    ... | python3 busy_now_ba.py
"""
import re
import sys

out = []
for line in sys.stdin:
    g, rest = line.split(" ", 1)
    rest = rest.strip()
    if rest == "-":
        print(f"GPU {g}: idle", file=sys.stderr)
        continue
    m = re.search(r"/workspace/cf513/(timestral_[A-Za-z0-9_]+?)(?:/|\s)", rest)
    run = m.group(1) if m else "unknown"
    if "train_head.py" in rest:
        k = re.search(re.escape(run) + r"(?:_r\d+)?_(\d+)k\.pth", rest)
        out.append(f"{g}=head:{run}:{k.group(1) if k else 'unknown'}")
    elif "score.py" in rest:
        e = re.search(r"eval/(\d+)k/([a-z0-9_]+)_([0-9a-f]{8})", rest)
        out.append(f"{g}=score:{run}:{e.group(1)}:{e.group(2)}" if e else f"{g}=score:{run}:unknown")
    elif "train.py" in rest:
        out.append(f"{g}=trainer:{run}")
    else:
        out.append(f"{g}=unknown")
    print(f"GPU {g}: {out[-1]}", file=sys.stderr)
print(" ".join(out))
