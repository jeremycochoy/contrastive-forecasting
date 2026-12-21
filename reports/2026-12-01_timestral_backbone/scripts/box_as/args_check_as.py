"""cf#513, 2026-12-21 (run_box_as_sphere_brief.md, cf-513as): check 2 of the brief before the start of the 2 sphere runs.
resolve_args.py of the orchestrator gives the resolved args (vars(parse_args(...))) of one code snapshot for one FLAGS string.

Check 2: the resolved args of each sphere run (code of the sphere commit) differ from those of its twin with no sphere (code
e2c14843, the code of the twin) only in latent_sphere, run_name and data_root:
  - run 0 (run C + the sphere) against run C (box_train/<run C>/run.env).
  - run 1 ([C] + L_rep + the sphere) against [C] + L_rep (elisa_train/<[C] + L_rep>/run.env).
latent_sphere must be "true" in the sphere run and "false" in the twin. The shape of both: 6 + 6 layers, width 256, 8 heads of
32, patch 16, forecast block 64. The twin of run 0 also has the values of resolved_args/C.json of the orchestrator.
The default of the commit (item 1 of implement_sphere_brief.md): the FLAGS of each twin with the code of the commit give
latent_sphere "true", and with --latent-sphere false they give "false" (the other keys of the twin stay the same).
    python3 args_check_as.py <sha8 of the sphere commit>   (prints each difference, then PASS or FAIL for each check)
"""
import json
import os
import subprocess
import sys

CF = os.environ.get("CF", "/home/jupyter/cf_runs/cf-513")
RA = f"{CF}/orchestrator/resolved_args"
SHA = sys.argv[1]
C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
REP = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
R0 = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
R1 = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
ENV = {"C": f"{CF}/box_train/{C}/run.env", "REP": f"{CF}/elisa_train/{REP}/run.env",
       "R0": f"{CF}/box_train/{R0}/run.env", "R1": f"{CF}/box_train/{R1}/run.env"}
ABSENT = "(absent)"


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(code8, flags):
    # The sphere commit: the private snapshot of this runner (runner/box_as/code_<sha8>). $CF/code_<sha8> is shared with other
    # agents). e2c14843: $CF/code_e2c14843.
    folder = f"{CF}/code_{code8}" if code8 == "e2c14843" else f"/home/jupyter/cf_runs/cf-513/runner/box_as/code_{code8}"
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", folder, *flags], capture_output=True,
                         text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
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
A = {"C": resolved("e2c14843", F["C"]), "REP": resolved("e2c14843", F["REP"]),
     "R0": resolved(SHA, F["R0"]), "R1": resolved(SHA, F["R1"])}
for n in A:
    print(f"{n}: code {'e2c14843' if n in ('C', 'REP') else SHA}, FLAGS {' '.join(F[n])}")
for mine, twin, name in (("R0", "C", "run 0 (run C + sphere) vs run C"), ("R1", "REP", "run 1 ([C] + L_rep + sphere) vs [C] + L_rep")):
    d = diff(A[twin], A[mine])
    for k in d:
        print(f"  {name}: {k}: twin {A[twin].get(k, ABSENT)}, sphere run {A[mine].get(k, ABSENT)}")
    ok = set(d) <= {"latent_sphere", "run_name", "data_root"} and A[mine]["latent_sphere"] == "true" \
        and A[twin]["latent_sphere"] == "false"
    check(f"check 2 ({name})", ok, f"{len(d)} keys differ: {', '.join(d)}; latent_sphere: twin {A[twin]['latent_sphere']}, "
          f"sphere run {A[mine]['latent_sphere']}; data_root: twin {A[twin]['data_root']}, sphere run {A[mine]['data_root']}")
for n in ("R0", "R1"):
    a = A[n]
    shape = (a["encoder_layers"], a["forecaster_layers"], a["width"], a["heads"], a["width"] // a["heads"], a["patch"],
             a["forecast_block"])
    check(f"shape ({n})", shape == (6, 6, 256, 8, 32, 16, 64),
          f"{shape[0]} + {shape[1]} layers, width {shape[2]}, {shape[3]} heads of {shape[4]}, patch {shape[5]}, "
          f"forecast block {shape[6]}")
ref = json.load(open(f"{RA}/C.json"))
d = [k for k in diff(ref, A["C"]) if k != "run_name"]
check("orchestrator C.json (run C, e2c14843)", not d, "the same values" if not d else "differs in " + ", ".join(d))
# The default of the commit: the twin FLAGS with the code of the commit.
for twin in ("C", "REP"):
    on = resolved(SHA, F[twin])
    off = resolved(SHA, F[twin] + ["--latent-sphere", "false"])
    d_off = diff(A[twin], off)
    check(f"default of {SHA} (the FLAGS of {twin})", on["latent_sphere"] == "true" and off["latent_sphere"] == "false"
          and not d_off, f"no --latent-sphere: {on['latent_sphere']}; --latent-sphere false: {off['latent_sphere']}; "
          f"with --latent-sphere false, keys that differ from the twin on e2c14843: {', '.join(d_off) or 'none'}")
print(f"args_check_as: {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
