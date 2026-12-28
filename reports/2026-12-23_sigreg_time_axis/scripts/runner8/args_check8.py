"""cf#528 λ=1/100 (run_brief_lambda100.md, "The args check": "against run3b.env read by the code c2d3a0da, only align_weight
(10 to 1.0), sigreg_lambda (None to 0.01) and run_name differ. Do it on elisa and again on the box"): args_check7.py of runner7
with ALLOWED for lambda100 (the FLAGS of rsphere_lambda100.env against those of scripts/run3b.env, both with the run tree
code_c2d3a0da), and part 2 against the code of run 3b (code_33e5df3d). No other change. The text of runner7:
cf#528 λ=1/10 (run_brief_lambda10.md, "The args check": "against run3b.env with 33e5df3d, only align_weight (10 to 2.25) and
run_name differ, 74 of 76 args equal. Do it again on the box"): args_check6.py of runner6 with ALLOWED for lambda10 (the FLAGS of
rsphere_lambda10.env with the run tree code_33e5df3d_cdn, against scripts/run3b.env with the plain tree code_33e5df3d). The text
of runner6:
cf#528 RSphere λ=1/41 at c = 1.44 (run_brief_c144.md: "only residual_variance (0.72 to 1.44) and run_name differ"):
args_check5.py of runner5 with ALLOWED for c144 (against the run.env of run 3b, code 33e5df3d). The text of runner5:
cf#528 L_align 1 (run_brief_lalign1.md: "only align_weight (10 to 0.25) and the run name differ"): args_check4.py of runner4
with ALLOWED for 3sphere1 (against run3b.env, code 33e5df3d) and 3clean1 (against run3clean.env, code 0ba21599 = 6ca9d28a).
The text of runner4: cf#528 4 runs (run_brief_4runs.md, "The checks": the args check of each run), from args_check.py of runs 2 to 3c. Parts:
  1. vars(train.parse_args(FLAGS)) of the new run against that of the reference FLAGS, both with the code of the new run: only
     the keys of ALLOWED[tag] differ (the change of the brief).
  2. The reference FLAGS with the code of the new run against the same FLAGS with the code of the reference: each key of both
     is equal (a new flag of the new code is listed with its value. A key mup_<name> that the old args do not have passes
     when its value is the MUP constant of the old code).
  3. The model of the new FLAGS (on the CPU, --compile false): its parameters (no teacher), and its arch_config. With a save
     (3sphere: the 50k save of run 3b): the arch_config of the save = that of the model, and the RATE_FLAGS of its optimizer
     file = those of the new args.
Exit code 0: PASS.
    python3 args_check8.py <tag> <run.env of the new run> <code of the new run> <reference run.env> <code of the reference>
        [<save> <optimizer file>]
"""
import json
import os
import subprocess
import sys

ALLOWED = {
    "lambda10": {"align_weight", "run_name"},   # rsphere_lambda10.env against run3b.env (code 33e5df3d)
    "lambda100": {"align_weight", "sigreg_lambda", "run_name"},   # rsphere_lambda100.env against run3b.env (code c2d3a0da)
}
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


def main(tag, new_env, new_code, ref_env, ref_code, save=None, optimizer=None):
    ok = True
    new = resolved(new_code, flags_of(new_env), True)
    a = new["args"]
    ref_new = resolved(new_code, flags_of(ref_env), False)["args"]
    print(f"1. {tag}: the resolved args of {new_env} against those of {ref_env}, both with the code {new_code}")
    diff = sorted(k for k in set(a) | set(ref_new) if a.get(k, "(absent)") != ref_new.get(k, "(absent)"))
    for k in diff:
        allowed = k in ALLOWED[tag]
        ok &= allowed
        print(f"   {k}: reference {ref_new.get(k, '(absent)')}, new {a.get(k, '(absent)')}: {'allowed' if allowed else 'NOT ALLOWED'}")
    print(f"   {len(set(a) & set(ref_new)) - len([k for k in diff if k in a and k in ref_new])} args equal, {len(diff)} differ")
    if os.path.realpath(ref_code) != os.path.realpath(new_code):
        old_all = resolved(ref_code, flags_of(ref_env), False)
        old, mup_old = old_all["args"], old_all["MUP"]
        print(f"2. the reference FLAGS: the code {new_code} against the code {ref_code}")
        for k in sorted(set(ref_new) | set(old)):
            n, o = ref_new.get(k, "(absent)"), old.get(k, "(absent)")
            if n == o:
                continue
            if k not in old:
                const = k.startswith("mup_") and k[4:] in mup_old and n == mup_old[k[4:]]
                print(f"   {k}: a flag of the new code, {n}" + (" (the MUP constant of the old code)" if const else ""))
            else:
                ok = False
                print(f"   {k}: old code {o}, new code {n}: NOT EQUAL")
        print(f"   {len(set(ref_new) & set(old))} keys in both codes")
    else:
        print("2. the reference has the code of the new run: no part 2")
    print(f"3. the model of the new FLAGS: {new['parameters']:,} parameters (no teacher); arch_config "
          f"{json.dumps(new['arch_config'], sort_keys=True)}")
    if save:
        import torch
        sys.path.insert(0, new_code)
        import model as M
        saved = M.config_of(torch.load(save, map_location="cpu", weights_only=False))
        same = saved == new["arch_config"]
        ok &= same
        print(f"   the arch_config of {os.path.basename(save)}: {'equal' if same else 'DIFFERENT'}")
        if not same:
            for k in sorted(set(saved) | set(new["arch_config"])):
                if saved.get(k) != new["arch_config"].get(k):
                    print(f"   {k}: save {saved.get(k)}, new {new['arch_config'].get(k)}")
        st = torch.load(optimizer, map_location="cpu", weights_only=False)
        rate = {k: st.get(k) for k in ("schedule", "steps", "lr", "warmup")}
        rate_new = {k: a.get(k) for k in rate}
        same = all(str(rate[k]) == str(rate_new[k]) or (isinstance(rate[k], float) and float(rate_new[k]) == rate[k])
                   for k in rate)
        ok &= same
        print(f"   the RATE_FLAGS of {os.path.basename(optimizer)} (step {st['step']}): {rate}; the new args {rate_new}: "
              f"{'equal' if same else 'DIFFERENT'}")
    print(f"args check {tag}: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:8]))
