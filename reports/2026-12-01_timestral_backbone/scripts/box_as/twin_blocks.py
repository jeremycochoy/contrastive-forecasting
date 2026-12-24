"""cf#513, 2026-12-21 (run_box_as_sphere_brief.md): the 1k-block means of the loss terms of [E] and [E+Lrep] (the elisa copies of the
losses CSV) beside those of their twins with no sphere ([C]: the results copy. [C] + L_rep: the elisa CSV to 25k, then the cf-513ar
CSV of its resume). A look for the stop rule only.
    python3 twin_blocks.py [<last n blocks>]
"""
import csv
import gzip
import os
import sys

CF = "/home/jupyter/cf_runs/cf-513"
R = f"{CF}/runner/wt_box_as/reports/2026-12-01_timestral_backbone/results"
E = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
REP = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
KEYS = ("loss", "l_align", "l_rep", "sigreg_e", "sigreg_h")


def blocks(*paths):
    out = {}
    for path in paths:
        if not os.path.exists(path):
            continue
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
            for r in csv.DictReader(f):
                b = (int(r["step"]) - 1) // 1000
                out.setdefault(b, {})[int(r["step"])] = {k: float(r[k]) for k in KEYS if r.get(k) not in ("", None)}
    return {b: {k: sum(d[k] for d in v.values()) / len(v) for k in next(iter(v.values()))} for b, v in out.items() if len(v) == 1000}


n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
pairs = (("[E]", blocks(f"{CF}/{E}/checkpoints/{E}_losses.csv"), "[C]",
          blocks(f"{R}/{C}/{C}_losses.csv.gz", f"{R}/{C}/{C}_r2_losses.csv.gz")),
         ("[E+Lrep]", blocks(f"{CF}/{EL}/checkpoints/{EL}_losses.csv"), "[C] + L_rep",
          blocks(f"{CF}/elisa_train/{REP}/checkpoints/{REP}_losses.csv", f"{CF}/{REP}/checkpoints/{REP}_r2_losses.csv")))
for name, mine, tname, twin in pairs:
    for b in sorted(mine)[-n:]:
        f = lambda d: " ".join(f"{k}={v:.2f}" for k, v in d.items()) if d else "n/a"
        print(f"{b + 1}k | {name} {f(mine[b])} | {tname} {f(twin.get(b))}")
