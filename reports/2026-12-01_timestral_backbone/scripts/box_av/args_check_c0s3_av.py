"""cf#513, 2026-12-23 (the order of the orchestrator of about 13:35 UTC): the check of the third seed of blue before its start on cf-513bh.
[C0 seed 3] (f2c21236) against blue with the sphere (f2c21236): only seed, run_name and data_root differ (the resolved args of
resolve_args.py, as args_check_bdbe_av.py did for the seed 2).
    python3 args_check_c0s3_av.py
"""
import json
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_av"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
C0 = BS + "_abC0_seed3"


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(code, flags):
    out = subprocess.run([sys.executable, f"{CF}/orchestrator/resolved_args/resolve_args.py", code, *flags], capture_output=True,
                         text=True)
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


name = "[C0 seed 3] vs blue with the sphere"
a = resolved(f"{W}/code_f2c21236", flags_of(f"{CF}/box_archive/cf-513ar_2026-12-21/cf513/{BS}/run.env"))
b = resolved(f"{W}/code_f2c21236", flags_of(f"{CF}/box_train/{C0}/run.env"))
d = sorted(k for k in set(a) | set(b) if a.get(k, "(absent)") != b.get(k, "(absent)"))
for k in d:
    if k != "run_name":
        print(f"  {name}: {k}: reference {a.get(k, '(absent)')}, run {b.get(k, '(absent)')}")
ok = set(d) <= {"seed", "run_name", "data_root"} and a.get("seed") == 1 and b.get("seed") == 3
print(f"{name}: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}")
sys.exit(0 if ok else 1)
