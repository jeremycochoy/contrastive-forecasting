"""cf#528 run 3c (run_brief_r3c.md, "The go", and the args_check.py of runs 2 to 3b): the args check before the trainer. The resolved
args of run 3c differ from the args in the 80k save of [S64] only in the teacher, the EMA settings, sigreg_h, sigreg_t,
sigreg_batch, sigreg_residual, residual_variance, sigreg_h_sphere, data_root and run_name. 1b: they differ from the args of
the command of run 3b (code 33e5df3d, the run.env of its run folder) only in sigreg_h_sphere and run_name (the brief).

The saves of [S64] hold no args record: the 80k save holds the weights and the arch_config of the model, and its optimizer
file holds the step and the RATE_FLAGS. Thus the check has 3 parts:
  1. vars(train.parse_args(FLAGS)) of the new run (the code 6d0067a1, run.env of the run folder) against that of the command
     that wrote the 80k save of [S64] (the code f2c21236, the FLAGS of its cf-513ar run.env). That command also had
     --resume <its 20k save>: a resume of the same run, thus left out here.
  2. The arch_config of the model that the new FLAGS build (on the CPU, --compile false) against the arch_config of the 80k save.
  3. The RATE_FLAGS of the new args against the record of the 80k optimizer file of [S64].
The code of #523 (the base of the PR) makes the 4 constants MUP of f2c21236 (train.py) flags: --mup-base-width,
--mup-base-layers, --mup-init-input and --mup-init-output, with the same defaults. A key mup_<name> that the old args do not
have passes when its value is the constant MUP[<name>] of the old code ("the MUP constant of f2c21236").
Exit code 0: PASS.
    python3 args_check.py <run.env of run 3c> <code c9239c99> <run.env of [S64]> <code f2c21236> <80k save> <80k optimizer file> \
        <run.env of run 3b> <code 33e5df3d>
"""
import json
import os
import subprocess
import sys

ALLOWED = {"teacher", "ema_tau", "ema_schedule", "sigreg_h", "sigreg_t", "sigreg_batch", "sigreg_residual", "residual_variance",
           "sigreg_h_sphere", "data_root", "run_name"}
ALLOWED_R3 = {"sigreg_h_sphere", "run_name"}
NEW_OFF = {}   # run 3c: no loss weight of the new code at 0 to check against [S64]
RESOLVE = r"""
import json, os, sys
code = sys.argv[1]
sys.path.insert(0, code)
os.chdir(code)
import torch
import train
a = train.parse_args(sys.argv[3:])
out = {"args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(vars(a).items())},
       "MUP": getattr(train, "MUP", {})}
if sys.argv[2] == "build":
    import model as M
    a.compile = False
    torch.manual_seed(0)
    m, _ = train.build(a, torch.device("cpu"))
    out["arch_config"] = M.config_of(m.state_dict())
    out["parameters"] = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("teacher_"))
print(json.dumps(out, default=str))
"""


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout.split()


def resolved(code, flags, build):
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1",
           "HOME": os.environ.get("HOME", "/home/jupyter")}
    r = subprocess.run([sys.executable, "-c", RESOLVE, code, "build" if build else "args", *flags],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"FAIL: parse_args of {code}: {r.stderr.strip()[-600:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main(new_env, new_code, old_env, old_code, save, optimizer, r3_env, r3_code):
    import torch
    sys.path.insert(0, new_code)
    import model as M
    new = resolved(new_code, flags_of(new_env), True)
    old_all = resolved(old_code, flags_of(old_env), False)
    old, mup_old = old_all["args"], old_all["MUP"]
    a = new["args"]
    ok = True
    print(f"1. the resolved args: the new run ({new_code}, {new_env}) against the command of the 80k save of [S64] "
          f"({old_code}, {old_env}; its --resume <20k save> left out)")
    diff = sorted(k for k in set(a) | set(old) if a.get(k, "(absent)") != old.get(k, "(absent)"))
    for k in diff:
        const = k not in old and k.startswith("mup_") and k[4:] in mup_old and a[k] == mup_old[k[4:]]
        off = k not in old and k in NEW_OFF and a.get(k) == NEW_OFF[k]
        allowed = k in ALLOWED or const or off
        ok &= allowed
        tag = ("the MUP constant of the old code: same value" if const else
               "a loss weight that the old code does not have: 0, the term is off as in [S64]" if off else
               ("allowed" if allowed else "NOT ALLOWED"))
        print(f"   {k}: [S64] {old.get(k, '(absent)')}, new {a.get(k, '(absent)')}: {tag}")
    print(f"   MUP of the old code: {mup_old}; mup (muP on): [S64] {old.get('mup')}, new {a.get('mup')}")
    print(f"   {len(set(a) & set(old)) - len([k for k in diff if k in a and k in old])} args equal, {len(diff)} differ")
    r3 = resolved(r3_code, flags_of(r3_env), False)["args"]
    print(f"1b. the resolved args: run 3c against the command of run 3b ({r3_code}, {r3_env})")
    diff3 = sorted(k for k in set(a) | set(r3) if a.get(k, "(absent)") != r3.get(k, "(absent)"))
    for k in diff3:
        allowed = k in ALLOWED_R3
        ok &= allowed
        print(f"   {k}: run 3b {r3.get(k, '(absent)')}, run 3c {a.get(k, '(absent)')}: {'allowed' if allowed else 'NOT ALLOWED'}")
    print(f"   {len(set(a) & set(r3)) - len([k for k in diff3 if k in a and k in r3])} args equal, {len(diff3)} differ")
    saved = M.config_of(torch.load(save, map_location="cpu", weights_only=False))
    built = new["arch_config"]
    same = saved == built
    ok &= same
    print(f"2. the arch_config of the model of the new FLAGS against that of the 80k save ({os.path.basename(save)}): "
          f"{'equal' if same else 'DIFFERENT'}: {json.dumps(built, sort_keys=True)}")
    if not same:
        for k in sorted(set(saved) | set(built)):
            if saved.get(k) != built.get(k):
                print(f"   {k}: save {saved.get(k)}, new {built.get(k)}")
    print(f"   the new model: {new['parameters']:,} parameters (no teacher)")
    st = torch.load(optimizer, map_location="cpu", weights_only=False)
    rate = {k: st.get(k) for k in ("schedule", "steps", "lr", "warmup")}
    rate_new = {k: a.get(k) for k in rate}
    same = all(str(rate[k]) == str(rate_new[k]) or (isinstance(rate[k], float) and float(rate_new[k]) == rate[k])
               for k in rate)
    ok &= same
    print(f"3. the RATE_FLAGS: the 80k optimizer file of [S64] (step {st['step']}) {rate}, the new args {rate_new}: "
          f"{'equal' if same else 'DIFFERENT'}")
    print("args check: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:9]))
