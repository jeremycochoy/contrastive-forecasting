"""cf#513, 2026-12-23 (the order of the orchestrator of about 00:20 UTC): the checks of the 2 runs of cf-513bd and cf-513be before their start.
  A) [L9] (code df669ea0) against [E+Lrep] (f2c21236): only steps, encoder_layers, forecaster_layers, the muP flags (mup, mup_base_width,
     mup_base_layers, mup_init_input, mup_init_output), run_name and data_root differ. The model of the FLAGS has 17.14M parameters (the
     order), and muP sets a branch scale 6 / 9 and no attention scale (width 256 = the base width).
  B) [C0 seed 2] (f2c21236) against blue with the sphere (f2c21236): only seed, run_name and data_root differ.
    python3 args_check_bdbe_av.py
"""
import json
import os
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_av"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
L9 = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
C0 = BS + "_abC0_seed2"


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


fails = 0
for name, ref_code, ref_env, code, env, allowed in (
        ("[L9] vs [E+Lrep]", "f2c21236", f"{CF}/box_archive/cf-513as_2026-12-21/cf513/{EL}/run.env", "df669ea0", f"{CF}/box_train/{L9}/run.env",
         {"steps", "encoder_layers", "forecaster_layers", "mup", "mup_base_width", "mup_base_layers", "mup_init_input", "mup_init_output",
          "run_name", "data_root"}),
        ("[C0 seed 2] vs blue with the sphere", "f2c21236", f"{CF}/box_archive/cf-513ar_2026-12-21/cf513/{BS}/run.env", "f2c21236",
         f"{CF}/box_train/{C0}/run.env", {"seed", "run_name", "data_root"})):
    a, b = resolved(f"{W}/code_{ref_code}", flags_of(ref_env)), resolved(f"{W}/code_{code}", flags_of(env))
    d = sorted(k for k in set(a) | set(b) if a.get(k, "(absent)") != b.get(k, "(absent)"))
    for k in d:
        if k != "run_name":
            print(f"  {name}: {k}: reference {a.get(k, '(absent)')}, run {b.get(k, '(absent)')}")
    ok = set(d) <= allowed
    fails += not ok
    print(f"{name}: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}")
sys.path.insert(0, f"{W}/code_df669ea0")
import torch  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402
args = train.parse_args(flags_of(f"{CF}/box_train/{L9}/run.env") + ["--compile", "false"])
m, _ = train.build(args, torch.device("cpu"))
n = sum(p.numel() for name, p in m.named_parameters() if not name.startswith("teacher_"))
layers = [x for x in m.modules() if isinstance(x, (M.Layer,)) or type(x).__name__ == "TimestralLayer"]
scales = sorted({(x.attn_scale, x.branch_scale) for x in layers}, key=str)
ok = abs(n - 17.14e6) < 0.01e6 and scales == [(None, 6 / 9)]
fails += not ok
print(f"[L9] model: {n:,} parameters (the order: 17.14M), {len(layers)} layers, (attn_scale, branch_scale) {scales}: {'PASS' if ok else 'FAIL'}")
print(f"args_check_bdbe_av: {'PASS' if not fails else 'FAIL'}")
sys.exit(1 if fails else 0)
