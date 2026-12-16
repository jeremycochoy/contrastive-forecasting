"""cf#513, 2026-12-16: the line of the re-score of the 80k stop of an 8k EMA-ramp run (score.py of 8090b8a0, the Timestral decode,
the order of the orchestrator of about 21:23 UTC) at the end of its stop_80k.md, and its rows in scores.csv (decode ts and
ts_c1024, score_sha 8090b8a0), beside the B4 scores (b4 and b4_c1024, score_sha 3c5e53e4). A new call writes them again.
    python3 rescore_lines.py <rep0|rep1c>
"""
import csv
import re
import sys
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
E = CF / "runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results"
TERMS = ("short", "medium", "long")
run = f"timestral_w8192_d192h8_align_cov_{sys.argv[1]}_scratch_emaramp_d2z80k"


def scores(label):
    p = CF / run / "eval/80k" / label / "gift_eval_results"
    if not (p / "summary.txt").is_file() or sum(1 for _ in (p / "all_results.csv").open()) != 98:
        return None
    t = (p / "summary.txt").read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in ("GM-MASE", "GM-CRPS")}
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


new = {c: scores(f"{lab}_8090b8a0") for c, lab in ((8192, "ts"), (1024, "ts_c1024"))}
old = {c: scores(f"{lab}_3c5e53e4") for c, lab in ((8192, "b4"), (1024, "b4_c1024"))}
parts = []
for c in (8192, 1024):
    if new[c] is None:
        parts.append(f"at {c:,}: not yet")
        continue
    n, o = new[c], old[c]
    parts.append(f"at {c:,}: {n['GM-MASE']:.4f} / {n['GM-CRPS']:.4f} (B4: {o['GM-MASE']:.4f} / {o['GM-CRPS']:.4f}, difference "
                 f"{n['GM-MASE'] - o['GM-MASE']:+.4f} / {n['GM-CRPS'] - o['GM-CRPS']:+.4f})")
mark = "The re-score with the Timestral decode"
line = (f"{mark} (the order of the orchestrator of about 21:23 UTC, cf-513am): the same 80k head, score.py of 8090b8a0 with "
        f"`--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS " + "; ".join(parts) + ".\n")
md = E / run / "stop_80k.md"
text = md.read_text()
text = text.split("\n" + mark)[0].rstrip("\n") + "\n\n" + line
md.write_text(text)
path = E / run / "scores.csv"
rows = list(csv.DictReader(path.open()))
fields = list(rows[0].keys())
rows = [r for r in rows if not (int(r["stop_k"]) == 80 and r["score_sha"] == "8090b8a0")]
for c, lab in ((8192, "ts"), (1024, "ts_c1024")):
    s = new[c]
    if s is None:
        continue
    r = {"run": run, "stop_k": 80, "decode": lab, "score_sha": "8090b8a0", "gm_mase": s["GM-MASE"], "gm_crps": s["GM-CRPS"],
         "configs": 97, **{f"{t}_gm_{x}": s[t][i] for t in TERMS for i, x in enumerate(("mase", "crps"))}}
    rows.append({k: r.get(k, "") for k in fields})
with path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(line, end="")
