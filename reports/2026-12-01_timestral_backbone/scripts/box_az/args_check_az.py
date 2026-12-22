# cf#513, 2026-12-22: args_check_ax.py of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
"""cf#513, 2026-12-22 (run_ablation_brief.md, "Checks, heads, rules"): the check of the resolved args of each row of the ablation
queue: "the resolved args differ from those of the reference only in the change of the row and run_name (and data_root)".
resolve_args.py of the orchestrator gives vars(parse_args(...)) of the code f2c21236 ($CF/code_f2c21236, tree md5 867b1101, the code
on the box) for the FLAGS of the run.env of each row (make_run_az.sh) and of its reference (the run.env of the archive).
A key that parse_args derives from the change counts as a part of the change, and the line says "derived":
  - row 10 (--dropout 0.1): compile true -> false (parse_args: "compile = arch timestral and dropout 0". The plan: "no
    torch.compile: slower").
  - row 16 (no --rep-positive): rep_positive constant -> pair (parse_args: "rep_positive or 'pair'". L_rep has the weight 0).
    python3 args_check_az.py <folder of the run folders> [<row> ...]
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_az"
RA = f"{CF}/orchestrator/resolved_args"
CODE = f"{CF}/code_f2c21236"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
REF = {"EL": (EL, f"{CF}/box_archive/cf-513as_2026-12-21/cf513/{EL}/run.env"),
       "BS": (BS, f"{CF}/box_archive/cf-513ar_2026-12-21/cf513/{BS}/run.env")}
DERIVED = {"10": {"compile"}, "16": {"rep_positive"}}


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(flags):
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", CODE, *flags], capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1",
                              "HOME": os.environ.get("HOME", "/home/jupyter")})
    if out.returncode != 0:
        return None, out.stderr.strip().splitlines()[-1][:300]
    return json.loads(out.stdout.strip().splitlines()[-1]), None


rows = [ln.rstrip("\n").split("\t") for ln in open(f"{W}/rows_az.tsv") if ln.strip() and not ln.startswith("#")]
want = set(sys.argv[2:])
refs = {k: resolved(flags_of(env))[0] for k, (_, env) in REF.items()}
bad = 0
for row, suffix, refn, change in rows:
    if want and row not in want:
        continue
    ref, _ = REF[refn]
    run = ref + suffix
    env = os.path.join(sys.argv[1], run, "run.env")
    a, err = resolved(flags_of(env))
    if a is None:
        print(f"row {row} {run}: FAIL: parse_args: {err}")
        bad += 1
        continue
    b = refs[refn]
    keys = {t.lstrip("-").replace("-", "_") for t in change.split() if t.startswith("-")}
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    allowed = keys | {"run_name", "data_root"} | DERIVED.get(row, set())
    ok = set(diff) <= allowed and keys <= set(diff) | {"rep_positive"}
    bad += not ok
    parts = []
    for k in diff:
        tag = " (derived)" if k in DERIVED.get(row, set()) else ("" if k in allowed else " (NOT ALLOWED)")
        parts.append(f"{k}: {b.get(k)} -> {a.get(k)}{tag}" if k != "run_name" else "run_name")
    print(f"row {row} ({change}): {'PASS' if ok else 'FAIL'}: {'; '.join(parts)}")
print(f"args_check_az: {'PASS' if not bad else 'FAIL'}: {bad} rows fail")
sys.exit(1 if bad else 0)
