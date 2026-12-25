"""cf#513, 2026-12-23: the final check of cf-513ax before the line "cf-513ax has no job" (the orchestrator destroys the box by hand). For each
job that cf-513ax claimed in ablation_claims/ (owner.txt "cf-513ax ..."):
  - a trainer <run>: the 80k pair (backbone and optimizer file) in S3 (the S3 record $CF/<run>/s3_box_record.tsv),
  - a head <run>_<k>k: the head final in S3 (the record) and the 3 score files on elisa ($CF/<run>/eval/<k>k/<label>_<sha8>/
    gift_eval_results/all_results.csv with 98 lines, the score code of the run from box_train/<run>/score.env),
  - a special head <[E+Lrep]>_80k_<variant>: the head final in S3 under heads_<variant>/ (head_object) and the score file in
    $CF/<[E+Lrep]>/results_box/.
It prints one line for each job (ok or MISSING with the cause) and the last line "final check: PASS" or "final check: FAIL (<n>)".
    python3 final_check_ax.py
"""
import os
import re
import subprocess
import sys

import boto3

CF = "/home/jupyter/cf_runs/cf-513"
C = f"{CF}/ablation_claims"
LABEL = "cf-513ax"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
LABS = ("ts", "ts_c8192", "ts_c1024")
s3 = boto3.client("s3", region_name="us-west-2")


def record(run):
    p = f"{CF}/{run}/s3_box_record.tsv"
    return open(p).read() if os.path.exists(p) else ""


def score_sha(run):
    p = f"{CF}/box_train/{run}/score.env"
    out = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$SCORE_CODE"', "_", p],
                         capture_output=True, text=True).stdout if os.path.exists(p) else ""
    return (out.split("code_")[-1][:8]) if "code_" in out else "f2c21236"


def lines(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0


bad = 0
for name in sorted(os.listdir(C)):
    try:
        owner = open(f"{C}/{name}/owner.txt").read().split()
    except OSError:
        continue
    if not owner or owner[0] != LABEL:
        continue
    m = re.fullmatch(rf"({re.escape(EL)})_80k_(resblock30k|linear15k)", name)
    if m:
        v = m.group(2)
        key = f"manual/cf_runs/cf-513/{EL}/heads_{v}/{EL}_80k_{v}_final.pth"
        try:
            s3.head_object(Bucket="model.artifacts", Key=key)
            in_s3 = True
        except Exception:
            in_s3 = False
        sc = f"{CF}/{EL}/results_box/score_{EL}_80k_{v}_ts_f2c21236.txt"
        ok = in_s3 and os.path.exists(sc)
        why = [w for w, b in (("no head final in S3", not in_s3), ("no score file", not os.path.exists(sc))) if b]
    elif re.search(r"_\d+k$", name):
        run, k = re.fullmatch(r"(.+)_(\d+)k", name).groups()
        rec = record(run)
        head = re.search(rf"/heads/{re.escape(run)}(?:_r\d+)?_{k}k_resblock(?:_r\d+)?_final\.pth$", rec, re.M) is not None
        sha = score_sha(run)
        rows = [lines(f"{CF}/{run}/eval/{k}k/{c}_{sha}/gift_eval_results/all_results.csv") for c in LABS]
        ok = head and all(r == 98 for r in rows)
        why = ([] if head else ["no head final in the S3 record"]) + [f"{c}: {r} lines" for c, r in zip(LABS, rows) if r != 98]
    else:
        run = name
        rec = record(run)
        ok = all(re.search(rf"/ckpt/{re.escape(run)}(?:_r\d+)?_80k{s}\.pth$", rec, re.M) for s in ("", "_optimizer"))
        why = [] if ok else ["no 80k pair in the S3 record"]
    bad += not ok
    print(f"{'ok' if ok else 'MISSING'} {name.replace(EL, '[EL]')}{': ' + ', '.join(why) if why else ''}")
procs = subprocess.run(["bash", "-c", "for p in $(pgrep -f '[p]ull_head_v4.sh|[p]ull_box_v2.sh|[s]pecial_head_ax.sh|[e]nd_copy_ax.sh'); do "
                        "tr '\\0' '\\n' < /proc/$p/environ 2> /dev/null | grep -q '^LABEL=cf-513ax$' && echo $p; "
                        "[ \"$(readlink /proc/$p/cwd)\" = /home/jupyter/cf_runs/cf-513/runner/box_ax ] && echo $p; done | sort -u"],
                       capture_output=True, text=True).stdout.split()
if procs:
    bad += 1
    print(f"MISSING: {len(procs)} pullers or copies of cf-513ax still run: {' '.join(procs)}")
print(f"final check: {'PASS' if not bad else f'FAIL ({bad})'}")
sys.exit(1 if bad else 0)
