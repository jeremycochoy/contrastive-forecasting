"""The table of one stop of the 3 runs of cf-513am (cf#513, run_w32k_ramp_brief.md and the orders of the orchestrator
of about 18:45 UTC). The runs (w32k_runs.json):
  - rep0 (L_rep weight 0) and rep1c (--rep-weight 1 --rep-positive constant): the flags of the 8k EMA-ramp run of the
    same L_rep weight with --window 32768 --batch-size 64 --patch 32.
  - l8: the flags of the 8k rep1c EMA-ramp run with --patch 32 --encoder-layers 8 --forecaster-layers 8 (window 8,192,
    batch 256).
The references of rep0 and rep1c at the same step:
  - the Timestral run moirai_cov8h_d2z_32k (the line "all 97 configs" of summary.csv of score_runs_box), at the contexts
    32,768 (step 80,000 only: the folder -ctx32768) and 8,192.
  - the 8k EMA-ramp run of the same L_rep weight (window 8,192, batch 256, its heads: 256 rows of 8,192), at the
    contexts 8,192 (its full context) and 1,024.
The references of l8 at the same step: the Timestral run moirai_cov8h_d2z (context 8,192) and the 8k rep1c EMA-ramp run
(contexts 8,192 and 1,024). Our scores: the summary.txt of the B4 scores in the elisa folder of each run (one head a stop:
256 rows of the window of the run, D2Z 15k). The contexts: 32,768 (full), 8,192 and 1,024 at window 32,768, and 8,192
(full) and 1,024 at window 8,192. Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS.
The stop rule of the brief: at 60k, a full-context GM-MASE more than 0.0186 above the best earlier stop of the run.
Lower is better.
    python3 w32k_stop_table.py <rep0|rep1c|l8> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import json
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
CONF = json.loads((Path(__file__).resolve().parent / "w32k_runs.json").read_text())
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "b4", 8192: "b4_c8192", 1024: "b4_c1024"}
REF8K_LABELS = {8192: "b4", 1024: "b4_c1024"}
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


def timestral(k, context, family="moirai_cov8h_d2z_32k"):
    name = f"{family}-step{k * 1000}" + ("-ctx32768" if context == 32768 else "")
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=("rep0", "rep1c", "l8"))
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k, sha = a.k, CONF["sha"]
    run, ref8k, ref_sha = CONF[a.which]["run"], CONF[a.which]["ref8k"], CONF["ref8k_sha"]
    labels = LABELS if a.which != "l8" else {8192: "b4", 1024: "b4_c1024"}
    me = {c: ours(run, labels[c], sha, k) for c in labels}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(labels)} scores are on elisa")
    if a.which == "l8":
        ts = {c: (timestral(k, c, "moirai_cov8h_d2z") if c == 8192 else None) for c in labels}
        ts_name = "Timestral 8k"
        what = ("window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 32, from scratch, the EMA ramp, L_rep "
                f"weight 1 with a constant positive; the flags of `{ref8k}` with `--patch 32 --encoder-layers 8 "
                "--forecaster-layers 8`")
    else:
        ts = {c: timestral(k, c) for c in labels}
        ts_name = "Timestral 32k"
        what = ("window 32,768, batch 64, patch 32, from scratch, the EMA ramp, " +
                ("L_rep weight 0" if a.which == "rep0" else "L_rep weight 1 with a constant positive") +
                f"; the flags of `{ref8k}` with `--window 32768 --batch-size 64 --patch 32`")
    r8 = {c: (ours(ref8k, REF8K_LABELS[c], ref_sha, k) if c in REF8K_LABELS else None) for c in labels}
    lines = [f"**{k}k stop** of `{run}` ({what}). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             f"| Context | This run at {k}k | {ts_name} at {k}k | 8k EMA-ramp run at {k}k |", "|---|---|---|---|"]
    for c in labels:
        lines.append(f"| {c:,} | {fmt(me[c])} | {fmt(ts[c])} | {fmt(r8[c])} |")
    lines += ["", "This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in labels:
        for name, r in ((f"{ts_name} at {k}k", ts[c]), (f"8k EMA-ramp run at {k}k", r8[c])):
            if r is None:
                continue
            for x in NOISE:
                d = me[c][x] - r[x]
                lines.append(f"| {c:,} | {name} | {x} | {me[c][x]:.4f} | {r[x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    rows = [(f"This run at {k}k, {c:,}", me[c]) for c in labels] + \
           [(f"{ts_name} at {k}k, {c:,}", ts[c]) for c in labels] + \
           [(f"8k EMA-ramp run at {k}k, {c:,}", r8[c]) for c in labels]
    for name, s in rows:
        if s is not None:
            lines.append(f"| {name} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    earlier = [(j, ours(run, "b4", sha, j)) for j in STOPS if j < k]
    earlier = [(j, s) for j, s in earlier if s is not None]
    if earlier:
        j, best = min(earlier, key=lambda t: t[1]["GM-MASE"])
        d = me[max(labels)]["GM-MASE"] - best["GM-MASE"]
        rule = ("ABOVE 0.0186: the stop rule stops the run." if d > 0.0186 else "not above 0.0186.") if k == 60 else \
            ("above 0.0186 (the stop rule applies at 60k only)." if d > 0.0186 else "not above 0.0186.")
        lines += ["", f"The full-context GM-MASE at {k}k minus the best earlier stop ({j}k, {best['GM-MASE']:.4f}): "
                  f"{d:+.4f}, {rule}"]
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
        new = [{"run": run, "stop_k": k, "decode": labels[c], "score_sha": sha, "gm_mase": me[c]["GM-MASE"],
                "gm_crps": me[c]["GM-CRPS"], "configs": 97,
                **{f"{t}_gm_{x}": me[c][t][i] for t in TERMS for i, x in enumerate(("mase", "crps"))}} for c in labels]
        order = ["b4", "b4_c8192", "b4_c1024"]
        out = sorted(keep + new, key=lambda r: (r["run"], int(r["stop_k"]), order.index(r["decode"])))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
