"""cf#513, 2026-12-16 (run_w32k_ramp_brief.md. 2026-12-18: "ref run" in place of "8k run" in the text, run_w32k_p32fb_brief.md): the check that the FLAGS of a run at window 32,768 differ from the FLAGS
of its 8k EMA-ramp run only in the flags that the orchestrator names (--window and --batch-size in the brief, and the
flags of a later order), and in --run-name. It prints each difference and PASS or FAIL.
    python3 flags_check.py <run.env of the ref run> <run.env of the new run> <allowed flag> [<allowed flag> ...]
"""
import shlex
import subprocess
import sys


def flags(path):
    out = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", path],
                         capture_output=True, text=True, check=True).stdout
    toks, d, key = shlex.split(out), {}, None
    for t in toks:
        if t.startswith("--"):
            key = t
            if key in d:
                raise SystemExit(f"FAIL: {key} twice in {path}")
            d[key] = None
        elif key is not None and d[key] is None:
            d[key] = t
        else:
            raise SystemExit(f"FAIL: a value with no flag in {path}: {t}")
    return d


old, new = flags(sys.argv[1]), flags(sys.argv[2])
allowed = set(sys.argv[3:]) | {"--run-name"}
bad = 0
for key in sorted(set(old) | set(new)):
    a, b = old.get(key, "(absent)"), new.get(key, "(absent)")
    if key in old and key in new and a == b:
        continue
    ok = key in allowed
    bad += not ok
    print(f"{key}: ref run {a if a is not None else '(no value)'}, new run {b if b is not None else '(no value)'}: "
          f"{'allowed' if ok else 'NOT ALLOWED'}")
same = sum(1 for k in old if k in new and old[k] == new[k])
print(f"{same} flags equal; {'PASS' if not bad else 'FAIL'}: the differences are only in {', '.join(sorted(allowed))}")
sys.exit(1 if bad else 0)
