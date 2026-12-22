"""cf#513, 2026-12-22 (run_box_av_f_brief.md, cf-513av): check 1 of the brief before the start of [F] and [F+Lrep].
resolve_args.py of the orchestrator gives the resolved args (vars(parse_args(...))) of one code snapshot for one FLAGS string.

Check 1: the resolved args of each run (code 3f3945b4) differ from those of its twin (code f2c21236, the code of the twin) only in
width, the 5 muP flags (mup, mup_base_width, mup_base_layers, mup_init_input, mup_init_output), run_name and data_root:
  - [F] against [E] (box_train/<[E]>/run.env);
  - [F+Lrep] against [E+Lrep] (box_train/<[E+Lrep]>/run.env).
The values: width 512 (twin 256), mup true, mup_base_width 256, mup_base_layers 6, mup_init_input 1, mup_init_output 1. The shape
of both runs: 6 + 6 layers, width 512, 8 heads of 64, patch 16, forecast block 64.
Information (no gate): the FLAGS of each twin with the code 3f3945b4 give the resolved args of the twin on f2c21236, apart from
the keys that f2c21236 does not have (the default of the commit is the old run).
    python3 args_check_av.py [<sha8 of the code of [F], 3f3945b4>]   (prints each difference, then PASS or FAIL for each check)
"""
import json
import os
import subprocess
import sys

CF = os.environ.get("CF", "/home/jupyter/cf_runs/cf-513")
RA = f"{CF}/orchestrator/resolved_args"
W = f"{CF}/runner/box_av"
SHA, TWIN_SHA = (sys.argv[1] if len(sys.argv) > 1 else "3f3945b4"), "f2c21236"
E = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
R0 = "timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
R1 = "timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
ENV = {"E": f"{CF}/box_train/{E}/run.env", "EL": f"{CF}/box_train/{EL}/run.env",
       "R0": f"{CF}/box_train/{R0}/run.env", "R1": f"{CF}/box_train/{R1}/run.env"}
ALLOWED = {"width", "mup", "mup_base_width", "mup_base_layers", "mup_init_input", "mup_init_output", "run_name", "data_root"}
WANT = {"width": 512, "mup": True, "mup_base_width": 256, "mup_base_layers": 6, "mup_init_input": 1.0, "mup_init_output": 1.0}
ABSENT = "(absent)"


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(code8, flags):
    # The code of [F]: the private snapshot of this runner (runner/box_av/code_<sha8>; $CF/code_<sha8> is shared with other agents).
    # f2c21236: the private snapshot of the runner of [E] (runner/box_as/code_f2c21236), the code of [E] and [E+Lrep].
    folder = f"{W}/code_{code8}" if code8 == SHA else f"{CF}/runner/box_as/code_{code8}"
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", folder, *flags], capture_output=True,
                         text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1",
                                         "HOME": os.environ.get("HOME", "/home/jupyter")})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py code_{code8}: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k, ABSENT) != b.get(k, ABSENT))


fails = []


def check(label, ok, detail):
    print(f"{label}: {'PASS' if ok else 'FAIL'}: {detail}")
    if not ok:
        fails.append(label)


F = {n: flags_of(e) for n, e in ENV.items()}
A = {"E": resolved(TWIN_SHA, F["E"]), "EL": resolved(TWIN_SHA, F["EL"]), "R0": resolved(SHA, F["R0"]), "R1": resolved(SHA, F["R1"])}
for n in A:
    print(f"{n}: code {TWIN_SHA if n in ('E', 'EL') else SHA}, FLAGS {' '.join(F[n])}")
for mine, twin, name in (("R0", "E", "[F] vs [E]"), ("R1", "EL", "[F+Lrep] vs [E+Lrep]")):
    d = diff(A[twin], A[mine])
    for k in d:
        print(f"  {name}: {k}: twin {A[twin].get(k, ABSENT)}, new run {A[mine].get(k, ABSENT)}")
    vals = {k: A[mine].get(k, ABSENT) for k in WANT}
    ok = set(d) <= ALLOWED and all(vals[k] == v for k, v in WANT.items())
    check(f"check 1 ({name})", ok, f"{len(d)} keys differ: {', '.join(d)}; the values of the new run: "
          + ", ".join(f"{k} {v}" for k, v in vals.items()) + f"; data_root: twin {A[twin].get('data_root')}, new run "
          f"{A[mine].get('data_root')}")
for n in ("R0", "R1"):
    a = A[n]
    shape = (a["encoder_layers"], a["forecaster_layers"], a["width"], a["heads"], a["width"] // a["heads"], a["patch"],
             a["forecast_block"])
    check(f"shape ({n})", shape == (6, 6, 512, 8, 64, 16, 64),
          f"{shape[0]} + {shape[1]} layers, width {shape[2]}, {shape[3]} heads of {shape[4]}, patch {shape[5]}, "
          f"forecast block {shape[6]}")
# Information: the default of the commit (the FLAGS of each twin with the code 3f3945b4).
for twin in ("E", "EL"):
    new = resolved(SHA, F[twin])
    d = diff(A[twin], new)
    extra = [k for k in d if k not in A[twin]]
    other = [k for k in d if k in A[twin]]
    print(f"information: the FLAGS of {twin} with the code {SHA}: the keys that differ from {twin} on {TWIN_SHA}: "
          f"{', '.join(other) or 'none'}; new keys of {SHA}: " + (", ".join(f"{k} {new[k]}" for k in extra) or "none"))
print(f"args_check_av: {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
