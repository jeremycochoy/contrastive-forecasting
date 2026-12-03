"""Check that a save of a run of cf#513 (the backbone and its optimizer file) loads from S3. Read only
on S3. The files go to a temporary folder of elisa, then leave it.

1. The rnd venv (boto3): download both files, then compare the md5 of each file with its S3 ETag.
2. /usr/bin/python3 (torch, CPU): the backbone loads with M.load_backbone of the run code, all its
   values are finite. The optimizer file loads, its moments are finite, and it gives the step.
    python3 s3_pair_check.py <run> <step in thousands> [<run code folder>] [<file stem>]
The file stem is <run> (default) or the name of a later start, <run>_r2 (a resumed run).
"""
import subprocess
import sys
import tempfile

RUN, K = sys.argv[1], int(sys.argv[2])
CODE = sys.argv[3] if len(sys.argv) > 3 else "/home/jupyter/cf_runs/cf-513/code_f7afc6e3"
PREFIX = f"manual/cf_runs/cf-513/{RUN}/ckpt/"
STEM = sys.argv[4] if len(sys.argv) > 4 else RUN
NAMES = [f"{STEM}_{K}k.pth", f"{STEM}_{K}k_optimizer.pth"]
VENV = "/home/jupyter/rnd/.venv/bin/python3"

with tempfile.TemporaryDirectory(dir="/home/jupyter/cf_runs/cf-513") as d:
    down = f'''
import boto3, hashlib, os
s3 = boto3.client("s3", region_name="us-west-2")
bad = 0
for n in {NAMES!r}:
    key = {PREFIX!r} + n
    h = s3.head_object(Bucket="model.artifacts", Key=key)
    p = os.path.join({d!r}, n)
    s3.download_file("model.artifacts", key, p)
    md5 = hashlib.md5(open(p, "rb").read()).hexdigest()
    same = md5 == h["ETag"].strip('"') and os.path.getsize(p) == h["ContentLength"]
    bad += not same
    print(f"{{n}}: {{os.path.getsize(p):,}} bytes, md5 {{md5}} = ETag: {{same}}")
raise SystemExit(bad)
'''
    r = subprocess.run([VENV, "-c", down], capture_output=True, text=True, timeout=1800)
    print(r.stdout.strip(), r.stderr[-600:].strip())
    if r.returncode == 0:
        load = f'''
import os, sys, torch
sys.path.insert(0, {CODE!r})
import model as M
d = {d!r}
finite = lambda ts: all(bool(torch.isfinite(t).all()) for t in ts if torch.is_floating_point(t))
sd = torch.load(os.path.join(d, {NAMES[0]!r}), map_location="cpu")
bb = M.load_backbone(os.path.join(d, {NAMES[0]!r}), torch.device("cpu"), "fp32")
print(f"backbone: {{len(sd)}} tensors, {{sum(t.numel() for t in sd.values()):,}} values, all finite: {{finite(sd.values())}}; "
      f"M.load_backbone: {{type(bb).__name__}}, query tokens {{getattr(bb, 'query_tokens', None)}}")
o = torch.load(os.path.join(d, {NAMES[1]!r}), map_location="cpu", weights_only=False)
st = o["optimizer_state_dict"]["state"]
print(f"optimizer file: step {{o['step']}}, real windows {{o['hf_rows_consumed']:,}}, synthetic rows {{o['synth_rows_consumed']:,}}, "
      f"{{len(st)}} parameter states, all finite: {{finite([x for s in st.values() for x in s.values() if torch.is_tensor(x)])}}")
'''
        r = subprocess.run(["/usr/bin/python3", "-W", "ignore", "-c", load], capture_output=True, text=True,
                           timeout=900, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin",
                                             "HOME": "/home/jupyter", "OMP_NUM_THREADS": "4"})
        print(r.stdout.strip(), r.stderr[-800:].strip())
sys.exit(r.returncode)
