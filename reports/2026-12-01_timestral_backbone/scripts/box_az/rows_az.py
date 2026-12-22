"""cf#513, 2026-12-22 (run_ablation_brief.md, cf-513az): the 19 rows of the shared ablation queue (15 L_align rows, then 4
contrastive rows, in the order of the tables of the brief: the order of the trainers in the queue).

Each row: the FLAGS of its reference (the run.env of the brief) with the change of its row, and the run name = the name of the
reference + the suffix of the row. A flag of the change that is in the FLAGS gets the new value in its place. A flag that is
not in the FLAGS goes before --run-name. Row 16 also removes "--rep-positive constant" (the brief: no --rep-positive).

The check of the brief (part "resolved args"): the resolved args (vars(train.parse_args(...)) of code_f2c21236, through
resolve_args.py of the orchestrator) of a row differ from those of its reference only in the keys of its change and run_name.
data_root stays /workspace/gift. Two keys follow from a change in train.parse_args, and the check accepts them:
  - row 10 (--dropout 0.1): compile false (train.py compiles only with --dropout 0: the compiled layers draw other masks),
  - row 16 (--rep-weight 0, no --rep-positive): rep_positive pair (train.py refuses --rep-positive with no L_rep weight).
Each key of the change must differ (a change with no effect fails).
It writes rows_flags_az.tsv (order, row, suffix, reference, run, FLAGS) and prints each difference, then PASS or FAIL for each row.
    python3 rows_az.py > logs/args_check_rows_az.txt
"""
import json
import subprocess
import sys

CF = "/home/jupyter/cf_runs/cf-513"
W = f"{CF}/runner/box_az"
RA = f"{CF}/orchestrator/resolved_args/resolve_args.py"
CODE = f"{CF}/code_f2c21236"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
REFS = {"E+Lrep": (EL, f"{CF}/box_archive/cf-513as_2026-12-21/cf513/{EL}/run.env"),
        "blue_sphere": (BS, f"{CF}/box_archive/cf-513ar_2026-12-21/cf513/{BS}/run.env")}
# (row, suffix, reference, change: (flag, value) pairs). The value None removes the flag and its value.
ROWS = [
    ("0", "_ab00_seed2", "E+Lrep", [("--seed", "2")]),
    ("1", "_ab01_noarma", "E+Lrep", [("--arma-ratio", "0")]),
    ("2", "_ab02_nocrossfade", "E+Lrep", [("--crossfade-ratio", "0")]),
    ("3", "_ab03_nomixup", "E+Lrep", [("--mixup-p", "0")]),
    ("4", "_ab04_ewma", "E+Lrep", [("--norm", "ewma")]),
    ("6", "_ab06_gru", "E+Lrep", [("--patch-embedding", "gru")]),
    ("8", "_ab08_noconv", "E+Lrep", [("--conv-kernel", "0")]),
    ("9", "_ab09_dropkey01", "E+Lrep", [("--dropkey", "0.1")]),
    ("10", "_ab10_dropout01", "E+Lrep", [("--dropout", "0.1")]),
    ("11", "_ab11_noema", "E+Lrep", [("--ema-tau", "0")]),
    ("12", "_ab12_nosigrege", "E+Lrep", [("--sigreg-e", "0")]),
    ("13", "_ab13_nosigregh", "E+Lrep", [("--sigreg-h", "0")]),
    ("16", "_ab16_noema_norep", "E+Lrep", [("--ema-tau", "0"), ("--rep-weight", "0"), ("--rep-positive", None)]),
    ("17", "_ab17_nosigreg", "E+Lrep", [("--sigreg-e", "0"), ("--sigreg-h", "0")]),
    ("18", "_ab18_emaconst", "E+Lrep", [("--ema-schedule", "constant")]),
    ("C4", "_abC4_nosphere", "blue_sphere", [("--latent-sphere", "false")]),
    ("C5", "_abC5_noema", "blue_sphere", [("--ema-tau", "0")]),
    ("C6", "_abC6_nosigreg", "blue_sphere", [("--sigreg-e", "0"), ("--sigreg-h", "0")]),
    ("C7", "_abC7_emaconst", "blue_sphere", [("--ema-schedule", "constant")]),
]
DERIVED = {"10": {"compile"}, "16": {"rep_positive"}}
ENV = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"}


def flags_of(env):
    return subprocess.run(["bash", "-c", 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"', "_", env],
                          capture_output=True, text=True, check=True).stdout


def resolved(flags):
    out = subprocess.run([sys.executable, RA, CODE, *flags.split()], capture_output=True, text=True, env=ENV)
    if out.returncode != 0:
        raise SystemExit(f"FAIL: resolve_args.py: {out.stderr[-600:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def apply(flags, ref_run, run, change):
    t = flags.split()
    assert t[-2:] == ["--run-name", ref_run], f"the FLAGS do not end with --run-name {ref_run}"
    for flag, value in change:
        if flag in t:
            i = t.index(flag)
            assert t.count(flag) == 1 and i + 1 < len(t) and not t[i + 1].startswith("--"), f"{flag}: not one flag with a value"
            if value is None:
                del t[i:i + 2]
            else:
                t[i + 1] = value
        elif value is not None:
            t[-2:-2] = [flag, value]
    t[-1] = run
    return " ".join(t)


bad = 0
ref_flags = {k: flags_of(env) for k, (_, env) in REFS.items()}
ref_args = {k: resolved(f) for k, f in ref_flags.items()}
for k, a in ref_args.items():
    print(f"reference {k} = {REFS[k][0]}: data_root {a['data_root']}, latent_sphere {a['latent_sphere']}, loss {a['loss']}, "
          f"ema_tau {a['ema_tau']}, ema_schedule {a['ema_schedule']}, sigreg_e {a['sigreg_e']}, sigreg_h {a['sigreg_h']}, "
          f"rep_weight {a['rep_weight']}, rep_positive {a['rep_positive']}, compile {a['compile']}")
lines = []
for order, (row, suffix, ref, change) in enumerate(ROWS):
    ref_run = REFS[ref][0]
    run = ref_run + suffix
    flags = apply(ref_flags[ref], ref_run, run, change)
    new, old = resolved(flags), ref_args[ref]
    keys = {f.lstrip("-").replace("-", "_") for f, _ in change}
    allowed = keys | {"run_name"} | DERIVED.get(row, set())
    d = sorted(k for k in set(old) | set(new) if old.get(k, "(absent)") != new.get(k, "(absent)"))
    for k in d:
        print(f"  row {row} {suffix}: {k}: {old.get(k, '(absent)')} ({ref}) -> {new.get(k, '(absent)')}"
              f"{'' if k in allowed else '   <- NOT ALLOWED'}")
    ok = set(d) == allowed and new["data_root"] == old["data_root"] == "/workspace/gift"
    bad += not ok
    print(f"row {row} {suffix}: {'PASS' if ok else 'FAIL'}: {len(d)} keys differ ({', '.join(d)}); "
          f"{len(set(old) & set(new)) - len(d)} keys equal; change: {' '.join(f if v is None else f + ' ' + v for f, v in change)}"
          f"{' (removed: --rep-positive)' if row == '16' else ''}")
    lines.append("\t".join([str(order), row, suffix, ref, run, flags]))
with open(f"{W}/rows_flags_az.tsv", "w") as f:
    f.write("order\trow\tsuffix\treference\trun\tflags\n" + "\n".join(lines) + "\n")
print(f"rows_flags_az.tsv: {len(lines)} rows")
print(f"rows_az: {'PASS' if not bad else 'FAIL'} ({len(ROWS) - bad} of {len(ROWS)} rows pass)")
sys.exit(1 if bad else 0)
