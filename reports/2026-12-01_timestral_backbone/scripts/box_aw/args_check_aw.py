"""cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md, cf-513aw): the check of the brief before the start. The resolved args
(vars(parse_args(...)) of resolve_args.py of the orchestrator, code f2c21236) of [SC64] and [SC128b] differ:
  1. from those of blue with the sphere only in the size flags (width, heads, encoder_layers, forecaster_layers), run_name and
     data_root.
  2. from those of [S64] (for [SC64]) and [S128] (for [SC128b]) only in the loss flags of blue (--loss contrastive
     --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5), run_name and data_root. The loss keys: loss,
     contrastive_weight, sigreg_e, sigreg_h, tau, the keys of the recipe of --loss contrastive that differ from those of the
     recipe of --loss align (train.LOSSES), and rep_weight ([S64] and [S128] give --rep-weight 0, and train.py refuses --rep-weight
     with --loss contrastive). [SC128b] also differs from [S128] in heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC).
It prints each difference, then PASS or FAIL.
    python3 args_check_aw.py
"""
import json
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RA = f"{CF}/orchestrator/resolved_args"
CODE = f"{CF}/code_f2c21236"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BS_ENV = f"{CF}/box_archive/cf-513ar_2026-12-21/cf513/{BS}/run.env"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SC64 = "timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SC128B = "timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SIZE = {"width", "heads", "encoder_layers", "forecaster_layers"}


def resolved(env):
    flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                           capture_output=True, text=True, check=True).stdout
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", CODE, *flags.split()], capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py {env}: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def recipe_keys():
    out = subprocess.run([sys.executable, "-c", "import sys, json; sys.path.insert(0, sys.argv[1]); import train; "
                          "a, c = train.LOSSES['align'], train.LOSSES['contrastive']; "
                          "print(json.dumps(sorted(k for k in set(a) | set(c) if a.get(k, '(absent)') != c.get(k, '(absent)'))))", CODE],
                         capture_output=True, text=True, cwd=CODE,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: the recipe keys: {out.stderr[-600:]}")
    return set(json.loads(out.stdout.strip().splitlines()[-1]))


LOSS = {"loss", "contrastive_weight", "sigreg_e", "sigreg_h", "tau", "rep_weight"} | recipe_keys()
print(f"the loss keys: {', '.join(sorted(LOSS))}")
bs = resolved(BS_ENV)
bad = 0
CASES = [("[SC64]", SC64, S64, "[S64]", 64, 4, set()),
         ("[SC128b]", SC128B, S128, "[S128]", 128, 4, {"heads"})]
for name, run, ref, refname, width, heads, extra in CASES:
    new = resolved(f"{CF}/box_train/{run}/run.env")
    ok_shape = (new["width"], new["heads"], new["encoder_layers"], new["forecaster_layers"], new["latent_sphere"], new["data_root"]) \
        == (width, heads, 3, 3, "true", None)
    for other, oname, allowed in [(bs, "blue with the sphere", SIZE | {"run_name", "data_root"}),
                                  (resolved(f"{CF}/box_train/{ref}/run.env"), refname, LOSS | {"run_name", "data_root"} | extra)]:
        d = sorted(k for k in set(other) | set(new) if other.get(k, "(absent)") != new.get(k, "(absent)"))
        for k in d:
            print(f"  {name} vs {oname}: {k}: {other.get(k, '(absent)')} ({oname}) -> {new.get(k, '(absent)')} ({name})"
                  f"{'' if k in allowed else '   <- NOT ALLOWED'}")
        ok = set(d) <= allowed and {"run_name", "data_root"} <= set(d) and ok_shape
        bad += not ok
        print(f"{name} vs {oname}: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ: {', '.join(d)}; "
              f"{len(set(other) & set(new)) - len(d)} keys equal")
    print(f"{name}: latent_sphere {new['latent_sphere']}, {new['encoder_layers']} + {new['forecaster_layers']} layers, width "
          f"{new['width']}, {new['heads']} heads of {new['width'] // new['heads']}, data_root {new['data_root']} (the Hub stream)")
print(f"args_check_aw: {'PASS' if not bad else 'FAIL'}")
sys.exit(1 if bad else 0)
