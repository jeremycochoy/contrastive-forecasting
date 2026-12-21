"""cf#513, 2026-12-21 (run_box_au_small_brief.md: args_check_s128_ar.py of box_ar for the run.env of [S128] on cf-513au, runner/box_au/runs/<S128>/run.env, and [S64]: box_train/<S64>/run.env of cf-513ar): the resolved args
(vars(parse_args(...)) of resolve_args.py of the orchestrator) of S128 differ from those of S64 (both code f2c21236) only in
width, heads and run_name. It prints each difference, then PASS or FAIL.
    python3 args_check_s128_ar.py
"""
import json
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RA = f"{CF}/orchestrator/resolved_args"
PAIRS = [("S128", "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
          "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k")]


def resolved(code, run):
    env = f"{CF}/runner/box_au/runs/{run}/run.env" if "d128h8" in run else f"{CF}/box_train/{run}/run.env"
    flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                           capture_output=True, text=True, check=True).stdout
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", code, *flags.split()], capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py {code}: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


bad = 0
for name, old, new in PAIRS:
    a, b = resolved(f"{CF}/code_f2c21236", old), resolved(f"{CF}/code_f2c21236", new)
    d = sorted(k for k in set(a) | set(b) if a.get(k, "(absent)") != b.get(k, "(absent)"))
    for k in d:
        print(f"  S128 vs S64: {k}: {a.get(k, '(absent)')} (S64) -> {b.get(k, '(absent)')} (S128)")
    ok = set(d) == {"width", "heads", "run_name"} and b.get("latent_sphere") == "true" and (b["width"], b["heads"]) == (128, 8)
    bad += not ok
    print(f"S128: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}; {len(set(a) & set(b)) - len(d)} keys equal; "
          f"latent_sphere {b.get('latent_sphere')}, {b['encoder_layers']} + {b['forecaster_layers']} layers, width {b['width']}, "
          f"{b['heads']} heads of {b['width'] // b['heads']}")
print(f"args_check_s128_au: {'PASS' if not bad else 'FAIL'}")
sys.exit(1 if bad else 0)
