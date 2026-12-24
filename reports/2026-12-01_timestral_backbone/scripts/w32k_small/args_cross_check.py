"""cf#513, 2026-12-21: the resolved args of a run on its own code against those of another run on its own code, in 2
processes (each code folder imports its own train.py). It prints each key that differs. Used for S64 on e2c14843 against
S64S on f2c21236: f2c21236 makes the latent sphere the default, thus the check on one code shows no latent_sphere key.
    python3 args_cross_check.py <code A> <run.env A> <code B> <run.env B>
"""
import json
import subprocess
import sys

GET = ("import json, subprocess, sys; sys.path.insert(0, sys.argv[1]); import train; "
       "f = subprocess.run(['bash', '-c', 'source \"$1\" > /dev/null 2>&1; printf %s \"$FLAGS\"', '_', sys.argv[2]], "
       "capture_output=True, text=True, check=True).stdout.split(); "
       "print(json.dumps(vars(train.parse_args(f)), default=str))")


def resolved(code, env):
    out = subprocess.run([sys.executable, "-c", GET, code, env], capture_output=True, text=True, check=True, cwd=code,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    return json.loads(out.stdout.strip().splitlines()[-1])


a, b = resolved(sys.argv[1], sys.argv[2]), resolved(sys.argv[3], sys.argv[4])
diff = sorted(k for k in set(a) | set(b) if a.get(k, "(absent)") != b.get(k, "(absent)"))
for k in diff:
    print(f"  {k}: A {a.get(k, '(absent)')}, B {b.get(k, '(absent)')}")
print(f"  {sum(1 for k in a if k in b and a[k] == b[k])} args equal, {len(diff)} differ")
