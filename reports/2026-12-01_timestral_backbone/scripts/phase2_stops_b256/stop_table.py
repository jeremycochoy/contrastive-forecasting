"""The table of one stop of Task A or Task B of run_phase2_stops_brief.md (cf#513, 2026-12-16).

Task A: phase 2 of the width-192 run (timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k: window 32,768, batch 64, from
the _r4_80k save of stage one, D2Z over 80,000 steps) at the stop k, against its start (the 80k stop of stage one,
timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k) and against the Timestral run moirai_cov8h_d2z_32k at step k.
Task B: the scratch run (timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k: the flags of phase 2 with no
--init-from and --batch-size 256) at the stop k, against phase 2 at the stop k and moirai_cov8h_d2z_32k at step k, and
the stop rule of the report (a full-context GM-MASE more than 0.0186 above the best earlier stop).

Our scores: the summary.txt of the B4 scores in the elisa folder of each run (one head a stop: 256 rows of 32,768, D2Z
15k, code 3c5e53e4, the contexts 32,768 (full), 8,192 and 1,024). Stage one: its 80k head (256 rows of 8,192, D2Z 15k,
code 384eda78, the contexts 8,192 (full) and 1,024). Timestral: the line "all 97 configs" of summary.csv of
score_runs_box (the context 8,192 at each step, and the context 32,768 at step 80,000 only). Noise thresholds of the report:
0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 stop_table.py <a|b> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
P2 = "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"
B = "timestral_w32768_d192h8_align_cov_rep0_scratch_b256_d2z80k"
R1 = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "b4", 8192: "b4_c8192", 1024: "b4_c1024"}
STOPS = (10, 20, 40, 60, 80)


def ours(run, label, sha, k):
    p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt"
    if not p.is_file():
        return None
    t = p.read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in NOISE}
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


def timestral(k, context):
    name = f"moirai_cov8h_d2z_32k-step{k * 1000}" + ("-ctx32768" if context == 32768 else "")
    p = TS / name / "summary.csv"
    if context not in (8192, 32768) or not p.is_file():
        return None
    rows = {r["term"]: r for r in csv.DictReader(p.open())}
    out = {"GM-MASE": float(rows["all"]["gm_relative_mase"]), "GM-CRPS": float(rows["all"]["gm_relative_crps"])}
    for term in TERMS:
        out[term] = (float(rows[term]["gm_relative_mase"]), float(rows[term]["gm_relative_crps"]))
    return out


def fmt(s):
    return "n/a" if s is None else f"{s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}"


def verdict(d, x):
    return "within noise" if abs(d) <= NOISE[x] else ("better" if d < 0 else "worse")


def run_scores(run, k):
    return {c: ours(run, LABELS[c], "3c5e53e4", k) for c in LABELS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("a", "b"))
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k = a.k
    run = P2 if a.task == "a" else B
    me = run_scores(run, k)
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all 3 scores are on elisa")
    ts = {c: timestral(k, c) for c in LABELS}
    if a.task == "a":
        ref_name = "Start (stage one at 80k)"
        ref = {32768: None, 8192: ours(R1, "b4", "384eda78", 80), 1024: ours(R1, "b4_c1024", "384eda78", 80)}
        head = (f"**{k}k stop** of `{P2}` (phase 2: window 32,768, batch 64, from the `_r4_80k` save of stage one, D2Z "
                "over 80,000 steps). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.")
    else:
        ref_name = f"Phase 2 at {k}k"
        ref = run_scores(P2, k)
        head = (f"**{k}k stop** of `{B}` (Task B: the flags of phase 2 with no `--init-from` and with `--batch-size 256`, "
                "from scratch, D2Z over 80,000 steps). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.")
    lines = [head, ""]
    me_name = "Phase 2" if a.task == "a" else "Task B"
    lines += [f"| Context | {me_name} at {k}k | {ref_name} | Timestral 32k at {k}k |", "|---|---|---|---|"]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | {fmt(ref[c])} | {fmt(ts[c])} |")
    lines += ["", f"{me_name} minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in LABELS:
        for name, r in ((ref_name, ref[c]), (f"Timestral 32k at {k}k", ts[c])):
            if r is None:
                continue
            for x in NOISE:
                d = me[c][x] - r[x]
                lines.append(f"| {c:,} | {name} | {x} | {me[c][x]:.4f} | {r[x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    for c in LABELS:
        lines.append(f"| {me_name} at {k}k, {c:,} | " + " | ".join(f"{me[c][t][0]:.4f} / {me[c][t][1]:.4f}" for t in TERMS) + " |")
    for c in LABELS:
        if ref[c] is not None:
            lines.append(f"| {ref_name}, {c:,} | " + " | ".join(f"{ref[c][t][0]:.4f} / {ref[c][t][1]:.4f}" for t in TERMS) + " |")
    for c in LABELS:
        if ts[c] is not None:
            lines.append(f"| Timestral 32k at {k}k, {c:,} | " + " | ".join(f"{ts[c][t][0]:.4f} / {ts[c][t][1]:.4f}" for t in TERMS) + " |")
    if a.task == "b":
        earlier = [(j, ours(B, "b4", "3c5e53e4", j)) for j in STOPS if j < k]
        earlier = [(j, s) for j, s in earlier if s is not None]
        if earlier:
            j, best = min(earlier, key=lambda t: t[1]["GM-MASE"])
            d = me[32768]["GM-MASE"] - best["GM-MASE"]
            lines += ["", f"The stop rule of the report: the full-context GM-MASE at {k}k minus the best earlier stop ({j}k, "
                      f"{best['GM-MASE']:.4f}) is {d:+.4f}: " + ("ABOVE 0.0186: the rule stops the run." if d > 0.0186 else
                                                                  "not above 0.0186.")]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.md:
        Path(a.md).write_text(text)
    if a.csv:
        path = Path(a.csv)
        old = list(csv.DictReader(path.open())) if path.is_file() else []
        fields = ["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs"] + \
                 [f"{t}_gm_{x}" for t in TERMS for x in ("mase", "crps")]
        keep = [r for r in old if not (r["run"] == run and int(r["stop_k"]) == k)]
        new = [{"run": run, "stop_k": k, "decode": LABELS[c], "score_sha": "3c5e53e4", "gm_mase": me[c]["GM-MASE"],
                "gm_crps": me[c]["GM-CRPS"], "configs": 97,
                **{f"{t}_gm_{x}": me[c][t][i] for t in TERMS for i, x in enumerate(("mase", "crps"))}} for c in LABELS]
        rows = sorted(keep + new, key=lambda r: (r["run"], int(r["stop_k"]), list(LABELS.values()).index(r["decode"])))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
