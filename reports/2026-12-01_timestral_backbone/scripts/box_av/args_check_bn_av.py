"""cf#513, 2026-12-22 (the order of the user via the orchestrator, about 12:00 UTC): the check of the third trainer of cf-513av before its
start: "Check that the resolved args differ from those of blue only in representation_pair and run_name." resolve_args.py of the
orchestrator gives vars(parse_args(...)) of the code f2c21236 (the private snapshot of this runner) for the FLAGS of each run.env:
  - [BN] = timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k (box_train/<[BN]>/run.env);
  - blue with the sphere: the source run.env of the order (box_archive/cf-513ar_2026-12-21/cf513/<blue sphere>/run.env).
The order also says "on the Hub stream like [F]": [BN] has no --data-root, so data_root differs too (None against /workspace/gift:
the same draws). The test: the keys that differ are representation_pair (blue true, [BN] false), run_name and data_root.
    python3 args_check_bn_av.py
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RA = f"{CF}/orchestrator/resolved_args"
CODE = f"{CF}/runner/box_av/code_f2c21236"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BN = "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
ENV = {"blue sphere": f"{CF}/box_archive/cf-513ar_2026-12-21/cf513/{BS}/run.env", "[BN]": f"{CF}/box_train/{BN}/run.env"}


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


A = {n: resolved(flags_of(e)) for n, e in ENV.items()}
for n, e in ENV.items():
    print(f"{n}: code f2c21236, FLAGS {' '.join(flags_of(e))}")
d = sorted(k for k in set(A["blue sphere"]) | set(A["[BN]"]) if A["blue sphere"].get(k) != A["[BN]"].get(k))
for k in d:
    print(f"  {k}: blue sphere {A['blue sphere'].get(k)}, [BN] {A['[BN]'].get(k)}")
ok = set(d) <= {"representation_pair", "run_name", "data_root"} and "representation_pair" in d \
    and str(A["[BN]"]["representation_pair"]).lower() == "false"
print(f"args_check_bn_av: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)} (the order: representation_pair and "
      "run_name; data_root: the Hub stream of the order)")
sys.exit(0 if ok else 1)
