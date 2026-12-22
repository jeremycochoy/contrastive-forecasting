"""cf#513, 2026-12-22 (the order of the orchestrator of about 21:15 UTC: row 6 on the code 3f352926): the checks before the start:
(1) the resolved args of row 6 (code 3f352926) differ from those of [E+Lrep] (code f2c21236, the run.env of box_archive/cf-513as) only in
patch_embedding, run_name and data_root; (2) the model of the FLAGS of row 6 (train.build of 3f352926 on the CPU, --compile false) has a
GRU patch embedding whose GRU has input_size 2 (a value and its missing-value flag), and the skip reads the 16 values and the 16 flags.
    python3 gru_check_bb.py
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_av"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
A6 = EL + "_ab06_gru"


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(code, flags):
    out = subprocess.run([sys.executable, f"{CF}/orchestrator/resolved_args/resolve_args.py", code, *flags], capture_output=True,
                         text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1",
                                         "HOME": os.environ.get("HOME", "/home/jupyter")})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


fl = flags_of(f"{CF}/box_train/{A6}/run.env")
ref = resolved(f"{W}/code_f2c21236", flags_of(f"{CF}/box_archive/cf-513as_2026-12-21/cf513/{EL}/run.env"))
row = resolved(f"{W}/code_3f352926", fl)
d = sorted(k for k in set(ref) | set(row) if ref.get(k) != row.get(k))
for k in d:
    print(f"  {k}: [E+Lrep] (f2c21236) {ref.get(k)}, row 6 (3f352926) {row.get(k)}")
ok1 = set(d) == {"patch_embedding", "run_name", "data_root"} and row["patch_embedding"] == "gru"
print(f"check 1 (resolved args): {'PASS' if ok1 else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}")
sys.path.insert(0, f"{W}/code_3f352926")
import torch  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402
args = train.parse_args(fl + ["--compile", "false"])
m, _ = train.build(args, torch.device("cpu"))
enc = [mod for mod in m.modules() if isinstance(mod, M.GRUEncoder)]
for e in enc:
    print(f"  GRUEncoder: W {e.W}, flags {e.flags}, gru.input_size {e.gru.input_size}, skip {e.skip.in_features} -> {e.skip.out_features}")
ok2 = len(enc) >= 1 and all(e.gru.input_size == 2 and e.flags == 16 for e in enc)
print(f"check 2 (the GRU reads a value and its flag): {'PASS' if ok2 else 'FAIL'}: {len(enc)} GRU encoders (student, teacher)")
print(f"gru_check_bb: {'PASS' if ok1 and ok2 else 'FAIL'}")
sys.exit(0 if ok1 and ok2 else 1)
