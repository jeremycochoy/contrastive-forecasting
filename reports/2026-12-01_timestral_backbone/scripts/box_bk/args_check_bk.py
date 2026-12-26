"""cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md, check 1 before the start): the resolved train.py args of [L9-Fixed] (code 756450d0,
the FLAGS of box_train/<run>/run.env) against those of [L9] (code df669ea0, line 7 of the run.env of box_files_cf-513bc). The keys of
both codes may differ only in run_name. The code 756450d0 adds 2 keys: completep (it must be False) and mup_rule (it must be "mup").
Exit code 0 and the last line PASS: the check passes.
    python3 args_check_bk.py
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
L9 = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
RUN = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k"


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


a = resolved(f"{CF}/runner/box_av/code_df669ea0", flags_of(f"{CF}/{L9}/box_files_cf-513bc/run.env"))
b = resolved(f"{CF}/code_756450d0", flags_of(f"{CF}/box_train/{RUN}/run.env"))
common = sorted(set(a) & set(b))
differ = [k for k in common if a[k] != b[k]]
new = {k: b[k] for k in sorted(set(b) - set(a))}
gone = sorted(set(a) - set(b))
print(f"[L9] (df669ea0): {len(a)} keys; [L9-Fixed] (756450d0): {len(b)} keys; {len(common)} keys in both")
for k in differ:
    print(f"  differs: {k}: [L9] {a[k]}, [L9-Fixed] {b[k]}")
print(f"  only in 756450d0: {new}; only in df669ea0: {gone or 'none'}")
print(f"  the muP keys of both: " + ", ".join(f"{k} {b[k]}" for k in common if k.startswith("mup")) + f"; data_root {b['data_root']}")
ok = differ == ["run_name"] and new == {"completep": False, "mup_rule": "mup"} and not gone and b["run_name"] == RUN
print(f"args_check_bk: {'PASS' if ok else 'FAIL'}: the resolved args differ only in run_name; the new keys are completep False and mup_rule mup")
sys.exit(0 if ok else 1)
