"""cf#513, 2026-12-22 (run_ablation_brief.md, rows 6 and 10 on cf-513av): the check of the smoke test of the brief: "the resolved args
differ from those of the reference only in the change of the row and run_name (and data_root)". Row 6 on cf-513bb reads the Hub stream
(no --data-root: data_root None). resolve_args.py of the orchestrator
gives vars(parse_args(...)) of the code f2c21236 for the FLAGS of [E+Lrep] (the run.env of box_archive/cf-513as_2026-12-21) and of each
row. Row 6: patch_embedding gru. Row 10: dropout 0.1, and compile false (f2c21236 sets compile false when the dropout is above 0).
    python3 args_check_ab_av.py
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RA = f"{CF}/orchestrator/resolved_args"
CODE = f"{CF}/runner/box_av/code_f2c21236"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
ROWS = {"_ab06_gru": {"patch_embedding": "gru"}, "_ab10_dropout01": {"dropout": 0.1, "compile": False}}


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(flags):
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", CODE, *flags], capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1",
                              "HOME": os.environ.get("HOME", "/home/jupyter")})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


ref = resolved(flags_of(f"{CF}/box_archive/cf-513as_2026-12-21/cf513/{EL}/run.env"))
fails = 0
for suffix, want in ROWS.items():
    a = resolved(flags_of(f"{CF}/box_train/{EL}{suffix}/run.env"))
    d = sorted(k for k in set(ref) | set(a) if ref.get(k) != a.get(k))
    for k in d:
        print(f"  {suffix}: {k}: [E+Lrep] {ref.get(k)}, the row {a.get(k)}")
    ok = set(d) <= set(want) | {"run_name", "data_root"} and all(a.get(k) == v for k, v in want.items())   # the brief: "(and data_root)"
    fails += not ok
    print(f"{suffix}: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}")
print(f"args_check_ab_av: {'PASS' if not fails else 'FAIL'}")
sys.exit(1 if fails else 0)
