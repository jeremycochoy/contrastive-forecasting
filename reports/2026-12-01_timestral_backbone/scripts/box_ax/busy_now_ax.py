"""cf#513, 2026-12-23: the BUSY_INIT of a new start of the dispatcher of cf-513ax, from the box: each GPU process (nvidia-smi) and its folder
(a trainer: /workspace/cf513/<run>, a head: <run>/heads with --backbone <run>_<k>k.pth, a score: <run>/eval/<k>k/<label>_<sha8>, a special
head: <[E+Lrep]>/heads_<variant> or <[E+Lrep]>/eval_<variant>). A GPU with no process gets the newest job of the dispatcher log when that
job started less than 10 min ago (a head or a special head that waits for its save from S3). It prints one line: "<gpu>=<job> ...".
    python3 busy_now_ax.py
"""
import datetime
import re
import subprocess

L = "/home/jupyter/cf_runs/cf-513/runner/box_ax/logs"
BOX, PORT = "root@76.71.90.228", "30302"
O = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
     "-o", "LogLevel=ERROR"]
CMD = ("for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do "
       "echo \"$(tr '\\0' '\\n' < /proc/$p/environ | grep ^CUDA_VISIBLE_DEVICES= | cut -d= -f2) $(readlink /proc/$p/cwd) "
       "$(tr '\\0' ' ' < /proc/$p/cmdline)\"; done")
out = subprocess.run(["ssh", "-n", *O, "-p", PORT, BOX, CMD], capture_output=True, text=True, timeout=120).stdout
busy = {}
for line in out.splitlines():
    g, cwd, *cmd = line.split()
    cmd = " ".join(cmd)
    rel = cwd.replace("/workspace/cf513/", "")
    m = re.fullmatch(r"(timestral_\w+?)/eval/(\d+)k/(\w+?)_([0-9a-f]{8})", rel)
    if m:
        busy[g] = f"score:{m.group(1)}:{m.group(2)}:{m.group(3)}"
        continue
    m = re.fullmatch(r"timestral_\w+?/(?:heads|eval)_(resblock30k|linear15k)(?:/ts_f2c21236)?", rel)
    if m:
        busy[g] = f"special:{m.group(1)}"
        continue
    m = re.fullmatch(r"(timestral_\w+?)/heads", rel)
    if m:
        k = re.search(r"_(\d+)k\.pth", cmd)
        busy[g] = f"head:{m.group(1)}:{k.group(1) if k else '?'}"
        continue
    if re.fullmatch(r"timestral_\w+", rel):
        busy[g] = f"trainer:{rel}"
        continue
    busy[g] = f"unknown:{rel}"
now = datetime.datetime.now(datetime.timezone.utc)
for line in reversed(open(f"{L}/jobs_ax.log").read().splitlines()[-400:]):
    m = re.match(r"(\S+Z) jobs_ax: (?:GPU (\d): (?:the special head (\w+) \(|score row \S+ (\d+)k (\w+) \()|row \S+ (\d+)k on GPU (\d): )", line)
    if not m:
        continue
    t = datetime.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    g = m.group(2) or m.group(7)
    if g in busy or (now - t).total_seconds() > 600:
        continue
    busy[g] = f"recent:{line[:120]}"
print(" ".join(f"{g}={j}" for g, j in sorted(busy.items())))
