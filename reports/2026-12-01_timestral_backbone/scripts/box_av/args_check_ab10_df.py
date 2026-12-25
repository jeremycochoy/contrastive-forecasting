"""cf#513, 2026-12-22 (the order of the orchestrator of about 22:40 UTC): the check of row 10 on the code df669ea0: the resolved args of
row 10 (df669ea0) against [E+Lrep] (f2c21236, the run.env of box_archive/cf-513as): only dropout, run_name and data_root differ, and
compile is true (as for [E+Lrep]: df669ea0 compiles with dropout). The keys that f2c21236 does not have (the new flags of the later code,
at their defaults) are listed apart.
    python3 args_check_ab10_df.py
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_av"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"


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


ref = resolved(f"{W}/code_f2c21236", flags_of(f"{CF}/box_archive/cf-513as_2026-12-21/cf513/{EL}/run.env"))
row = resolved(f"{W}/code_df669ea0", flags_of(f"{CF}/box_train/{EL}_ab10_dropout01/run.env"))
new = sorted(k for k in row if k not in ref)
d = sorted(k for k in ref if ref.get(k) != row.get(k))
for k in d:
    print(f"  {k}: [E+Lrep] (f2c21236) {ref.get(k)}, row 10 (df669ea0) {row.get(k)}")
print("  new keys of df669ea0 (not in f2c21236): " + (", ".join(f"{k} {row[k]}" for k in new) or "none"))
ok = set(d) == {"dropout", "run_name", "data_root"} and row["dropout"] == 0.1 and row["compile"] is True and ref["compile"] is True
print(f"args_check_ab10_df: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}; compile: [E+Lrep] {ref['compile']}, row 10 {row['compile']}")
sys.exit(0 if ok else 1)
