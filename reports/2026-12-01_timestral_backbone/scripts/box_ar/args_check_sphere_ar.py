"""cf#513, 2026-12-21 (the sphere runs of cf-513ar, the check of the orchestrator of 13:53 UTC): the resolved args
(vars(parse_args(...)) of resolve_args.py of the orchestrator) of blue and orange with the sphere (code f2c21236) differ from
those of blue and orange (code e2c14843) only in latent_sphere and run_name. It prints each difference, then PASS or FAIL.
    python3 args_check_sphere_ar.py
"""
import json
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RA = f"{CF}/orchestrator/resolved_args"
PAIRS = [("blue", "timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k",
          "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"),
         ("orange", "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k",
          "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k")]


def resolved(code, run):
    env = f"{CF}/box_train/{run}/run.env"
    flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                           capture_output=True, text=True, check=True).stdout
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", code, *flags.split()], capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py {code}: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


bad = 0
for name, old, new in PAIRS:
    a, b = resolved(f"{CF}/code_e2c14843", old), resolved(f"{CF}/code_f2c21236", new)
    d = sorted(k for k in set(a) | set(b) if a.get(k, "(absent)") != b.get(k, "(absent)"))
    for k in d:
        print(f"  {name} with the sphere vs {name}: {k}: {a.get(k, '(absent)')} (e2c14843) -> {b.get(k, '(absent)')} (f2c21236)")
    ok = set(d) == {"latent_sphere", "run_name"} and b.get("latent_sphere") == "true"
    bad += not ok
    print(f"{name} with the sphere: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}; {len(set(a) & set(b)) - len(d)} keys equal")
print(f"args_check_sphere_ar: {'PASS' if not bad else 'FAIL'}")
sys.exit(1 if bad else 0)
