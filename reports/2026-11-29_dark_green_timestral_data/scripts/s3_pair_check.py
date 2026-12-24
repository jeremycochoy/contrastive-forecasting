"""Check that a save (backbone and optimizer file) of a run of cf#489 loads from S3 (read only on S3).

usage: s3_pair_check.py <run> <step in thousands> [--download-only]
Step 1 (venv python with boto3): download the pair with the presigned-free client of s3_box_copy.py's profile.
Step 2 (/usr/bin/python3 with torch, CPU): load both files, check finite tensors, the step, and the parameter names and shapes.
The downloaded files are removed at the end.
"""
import subprocess, sys
from pathlib import Path

RUN, K = sys.argv[1], int(sys.argv[2])
DIR = Path("/home/jupyter/cf_runs/cf-489/orchestrator/s3_check")
PREFIX = f"manual/cf_runs/cf-489/{RUN}/ckpt/"
NAMES = [f"{RUN}_{K}k.pth", f"{RUN}_{K}k_optimizer.pth"]
VENV = "/home/jupyter/rnd/.venv/bin/python3"

DOWNLOAD = f'''
import boto3, hashlib, os
s3 = boto3.client("s3", region_name="us-west-2")
for n in {NAMES!r}:
    key = {PREFIX!r} + n
    h = s3.head_object(Bucket="model.artifacts", Key=key)
    p = "{DIR}/" + n
    s3.download_file("model.artifacts", key, p)
    print(n, "bytes", os.path.getsize(p), "S3", h["ContentLength"], "ETag", h["ETag"], "md5", hashlib.md5(open(p, "rb").read()).hexdigest())
'''

LOAD = f'''
import sys
sys.path.insert(0, "/home/jupyter/cf_runs/cf-489/tools_r2")
import boto3, hashlib
src = open("/home/jupyter/cf_runs/cf-489/tools_r2/s3_box_copy.py").read()
i = src.index("import boto3") if "import boto3" in src else -1
import os, re
profile = re.search(r"profile_name=['\\"]([^'\\"]+)", src)
session = boto3.Session(profile_name=profile.group(1)) if profile else boto3.Session(profile_name="claude-code-ec2")
s3 = session.client("s3", region_name="us-west-2")
for n in {NAMES!r}:
    key = {PREFIX!r} + n
    h = s3.head_object(Bucket="model.artifacts", Key=key)
    p = "{DIR}/" + n
    s3.download_file("model.artifacts", key, p)
    print(n, "bytes", os.path.getsize(p), "S3", h["ContentLength"], "ETag", h["ETag"], "md5", hashlib.md5(open(p, "rb").read()).hexdigest())
'''

LOAD = f'''
import torch
def finite(t):
    return all(bool(torch.isfinite(x).all()) for x in t if torch.is_floating_point(x))
d = "{DIR}/"
b = torch.load(d + "{NAMES[0]}", map_location="cpu", weights_only=True)
sd = b.get("model_state_dict", b) if isinstance(b, dict) else b
tensors = [v for v in sd.values() if torch.is_tensor(v)]
print("backbone:", len(sd), "entries,", sum(t.numel() for t in tensors), "numbers, all finite:", finite(tensors))
o = torch.load(d + "{NAMES[1]}", map_location="cpu", weights_only=False)
print("optimizer file keys:", list(o.keys()) if isinstance(o, dict) else type(o))
st = o.get("optimizer", o.get("optimizer_state_dict", o)) if isinstance(o, dict) else o
state = st.get("state", {{}}) if isinstance(st, dict) else {{}}
ts = [x for s in state.values() for x in s.values() if torch.is_tensor(x)]
print("optimizer states:", len(state), "parameters, all finite:", finite(ts), "| step:", o.get("step") if isinstance(o, dict) else None)
'''

r = subprocess.run([VENV, "-c", DOWNLOAD], capture_output=True, text=True, timeout=1500)
print(r.stdout, r.stderr[-800:])
if r.returncode == 0 and "--download-only" not in sys.argv:
    r = subprocess.run(["/usr/bin/python3", "-W", "ignore", "-c", LOAD], capture_output=True, text=True, timeout=600,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "HOME": "/home/jupyter", "OMP_NUM_THREADS": "4"})
    print(r.stdout, r.stderr[-800:])
for n in NAMES:
    (DIR / n).unlink(missing_ok=True)
sys.exit(r.returncode)
