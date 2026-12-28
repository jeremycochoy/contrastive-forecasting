"""cf#528 λ=1/100 (runner8): the model of the FLAGS of the run with 2 code trees, on the CPU (--compile false), each after
torch.manual_seed(1) (the seed of the run): the keys, the shapes and the values of the 2 state dicts, and the arch_config
(model.config_of). The run tree (c2d3a0da) trains the backbone and the head. The scores run score.py of code_33e5df3d (score.env
of run 3b), thus that code must read the same state dict.
    python3 same_init8.py <run.env> <code A> <code B>      (run3b.env: the code of run 3b has no --lambda, and the model
    flags of rsphere_lambda100.env are those of run3b.env)
"""
import json
import subprocess
import sys

RESOLVE = r"""
import io, json, os, sys
code = sys.argv[1]; sys.path.insert(0, code); os.chdir(code)
import torch, train, model as M
a = train.parse_args(sys.argv[2:]); a.compile = False
torch.manual_seed(1)
m, _ = train.build(a, torch.device("cpu"))
sd = {k: v for k, v in m.state_dict().items() if not k.startswith("teacher_")}
buf = io.BytesIO(); torch.save(sd, buf)
sys.stdout.buffer.write(buf.getvalue())
"""
env, code_a, code_b = sys.argv[1:4]
flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env], capture_output=True,
                       text=True, check=True).stdout.split()
import io  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

envs = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1",
        "HOME": os.environ.get("HOME", "/home/jupyter")}
sds = []
for code in (code_a, code_b):
    r = subprocess.run([sys.executable, "-c", RESOLVE, code, *flags], capture_output=True, env=envs)
    if r.returncode:
        raise SystemExit(f"FAIL {code}: {r.stderr.decode()[-600:]}")
    sds.append(torch.load(io.BytesIO(r.stdout), map_location="cpu", weights_only=False))
a, b = sds
keys = set(a) == set(b)
shapes = keys and all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype for k in a)
values = shapes and all(torch.equal(a[k], b[k]) for k in a)
sys.path.insert(0, code_b)
import model as MB  # noqa: E402
cfg_b_of_a, cfg_b_of_b = MB.config_of(a), MB.config_of(b)
print(f"{len(a)} tensors ({code_a}), {len(b)} tensors ({code_b}): keys {'equal' if keys else 'DIFFERENT'}, shapes and dtypes "
      f"{'equal' if shapes else 'DIFFERENT'}, values after torch.manual_seed(1) {'equal bit for bit' if values else 'DIFFERENT'}")
print(f"config_of of {code_b} on the state dict of {code_a}: {json.dumps(cfg_b_of_a, sort_keys=True)}; "
      f"{'equal' if cfg_b_of_a == cfg_b_of_b else 'DIFFERENT'} to that of its own state dict")
if not keys:
    print("only in A:", sorted(set(a) - set(b))[:20], "only in B:", sorted(set(b) - set(a))[:20])
sys.exit(0 if values and cfg_b_of_a == cfg_b_of_b else 1)
