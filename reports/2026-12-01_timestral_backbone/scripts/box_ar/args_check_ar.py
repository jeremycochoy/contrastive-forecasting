"""cf#513, 2026-12-21 (run_box_ar_brief.md, cf-513ar): the checks of the resolved args (vars(parse_args(...))) of blue and orange
before their start. resolve_args.py of the orchestrator gives the resolved args of one code snapshot for one FLAGS string.

Blue (run_w32k_c_blue_elisa_brief.md, checks 1 to 3):
  1. the resolved args of blue (e2c14843) differ from those of run C only in the loss keys (loss, contrastive_weight, tau,
     sigreg_e, sigreg_h, align_weight, rep_weight, representation_pair, forecast_negatives), run_name and data_root.
  2. the loss keys and negatives are equal to the resolved args of blue (code 151f228f, the FLAGS of
     results/timestral_w4096_tau25_cw20/run.env). Each other key that differs from blue has the value of run C.
  3. 6 + 6 layers, width 256, 8 heads of 32, patch 16, forecast block 64.
Orange (run_box_ar_brief.md): its resolved args differ from those of blue only in forecast_negatives, representation_pair and
run_name. These 2 keys and the other loss keys (and negatives) are equal to the resolved args of orange (code 3ca9ebd8, the
FLAGS of results/timestral_w4096_tau25_cw20_matched_norep/run.env). Check 3 also for orange.
At the end: the same values as the JSON files of the orchestrator (resolved_args/, its run names aside).
    python3 args_check_ar.py   (prints each difference, then PASS or FAIL for each check)
"""
import json
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
X = f"{CF}/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results"
RA = f"{CF}/orchestrator/resolved_args"
LOSS = ["loss", "contrastive_weight", "tau", "sigreg_e", "sigreg_h", "align_weight", "rep_weight", "representation_pair",
        "forecast_negatives"]
RUNS = {
    "C": (f"{CF}/code_e2c14843", f"{CF}/box_train/timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k/run.env"),
    "blue": (f"{CF}/code_e2c14843", f"{CF}/box_train/timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k/run.env"),
    "orange": (f"{CF}/code_e2c14843",
               f"{CF}/box_train/timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k/run.env"),
    "blue_151f": (f"{CF}/code_151f228f", f"{X}/timestral_w4096_tau25_cw20/run.env"),
    "orange_3ca9": (f"{CF}/code_3ca9ebd8", f"{X}/timestral_w4096_tau25_cw20_matched_norep/run.env"),
}
ORCH = {"C": "C.json", "blue": "C_blue.json", "orange": "C_orange.json", "blue_151f": "blue_151f.json",
        "orange_3ca9": "orange_3ca9.json"}
ABSENT = "(absent)"


def resolved(code, env):
    flags = subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                           capture_output=True, text=True, check=True).stdout
    out = subprocess.run([sys.executable, f"{RA}/resolve_args.py", code, *flags.split()], capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py {code}: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1]), flags


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k, ABSENT) != b.get(k, ABSENT))


A, F = {}, {}
for name, (code, env) in RUNS.items():
    A[name], F[name] = resolved(code, env)
    print(f"{name}: code {code.rsplit('_', 1)[-1]}, FLAGS {F[name]}")
fails = []


def check(label, ok, detail):
    print(f"{label}: {'PASS' if ok else 'FAIL'}: {detail}")
    if not ok:
        fails.append(label)


C, B, O, B1, O1 = A["C"], A["blue"], A["orange"], A["blue_151f"], A["orange_3ca9"]
# 1. blue against run C
d = diff(C, B)
for k in d:
    print(f"  blue vs run C: {k}: run C {C.get(k, ABSENT)}, blue {B.get(k, ABSENT)}")
allowed = set(LOSS) | {"run_name", "data_root"}
check("check 1 (blue vs run C)", set(d) <= allowed,
      f"{len(d)} keys differ: {', '.join(d)}; loss keys among them: {len(set(d) & set(LOSS))} of 9; "
      f"data_root {'differs' if 'data_root' in d else 'equal (' + str(B.get('data_root')) + ')'}")
# 2. the loss keys and negatives against blue (151f228f). The other differences have the value of run C.
bad2, notes = [], []
for k in LOSS + ["negatives"]:
    if k not in B1:
        notes.append(f"{k}: absent in 151f228f, blue {B.get(k)}")
        continue
    if B.get(k, ABSENT) != B1[k]:
        bad2.append(f"{k}: blue {B.get(k, ABSENT)}, 151f228f {B1[k]}")
others = [k for k in diff(B, B1) if k not in LOSS + ["negatives", "run_name"]]
not_c = [k for k in others if B.get(k, ABSENT) != C.get(k, ABSENT)]
for k in others:
    print(f"  blue vs 151f228f (not a loss key): {k}: blue {B.get(k, ABSENT)}, 151f228f {B1.get(k, ABSENT)}, run C "
          f"{C.get(k, ABSENT)}")
for n in notes:
    print(f"  note: {n}")
check("check 2 (blue loss keys vs 151f228f)", not bad2 and not not_c,
      f"the 9 loss keys and negatives: {'equal' if not bad2 else '; '.join(bad2)}; {len(others)} other keys differ from "
      f"151f228f, {len(others) - len(not_c)} of them with the value of run C"
      + (f" (NOT run C: {', '.join(not_c)})" if not_c else ""))
# 3. the shape of blue and orange
for name in ("blue", "orange"):
    a = A[name]
    shape = (a["encoder_layers"], a["forecaster_layers"], a["width"], a["heads"], a["width"] // a["heads"], a["patch"],
             a["forecast_block"])
    check(f"check 3 ({name})", shape == (6, 6, 256, 8, 32, 16, 64),
          f"{shape[0]} + {shape[1]} layers, width {shape[2]}, {shape[3]} heads of {shape[4]}, patch {shape[5]}, "
          f"forecast block {shape[6]}")
# orange against blue, and against orange (3ca9ebd8)
d = diff(B, O)
for k in d:
    print(f"  orange vs blue: {k}: blue {B.get(k, ABSENT)}, orange {O.get(k, ABSENT)}")
check("orange check 1 (vs blue)", set(d) == {"forecast_negatives", "representation_pair", "run_name"},
      f"{len(d)} keys differ: {', '.join(d)}")
bad = [f"{k}: orange {O.get(k, ABSENT)}, 3ca9ebd8 {O1.get(k, ABSENT)}" for k in LOSS + ["negatives"]
       if O.get(k, ABSENT) != O1.get(k, ABSENT)]
check("orange check 2 (loss keys vs 3ca9ebd8)", not bad,
      f"the 9 loss keys and negatives: {'equal' if not bad else '; '.join(bad)} "
      f"(forecast_negatives {O.get('forecast_negatives')}, representation_pair {O.get('representation_pair')})")
# the JSON files of the orchestrator (resolved_args/), the run names and data_root aside
for name, f in ORCH.items():
    ref = json.load(open(f"{RA}/{f}"))
    d = [k for k in diff(ref, A[name]) if k != "run_name"]
    check(f"orchestrator {f}", not d, "the same values" if not d else "differs in " + ", ".join(d))
print(f"args_check_ar: {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
