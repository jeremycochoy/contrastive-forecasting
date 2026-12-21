"""The table of one stop of run C with L_rep 1 on elisa (cf#513, run_w32k_c_rep1c_elisa_brief.md, fb32_stop_table.py of
w32k_fb32 for this run): `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k`, the flags of run C
(`timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k`) with `--rep-weight 1 --rep-positive constant`
in place of `--rep-weight 0` (L_rep 1, the positive pair removed, as red and R32), and the Hub stream (no --data-root).
Code e2c14843 for the training, the heads and the scores.
The references at the same step (the brief, "Records and messages"), at the contexts 32,768, 8,192 and 1,024:
  - run C (no L_rep, scores of e2c14843) and R32 (`timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k`,
    L_rep 1 with the constant positive, width 192, 8 + 8 layers, scores of 8090b8a0: the score.py of e2c14843): the Timestral
    decode, the same labels.
  - the Timestral runs moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3 (the line "all 97 configs" of summary.csv of
    score_runs_box of Timestral #25: the context 8,192 at each step, the context 32,768 at 80k only, no context 1,024).
Our scores: the summary.txt of the Timestral decode (labels ts, ts_c8192 and ts_c1024) in the elisa run folder (one head a
stop: 256 rows of 32,768 values, D2Z 15k). Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 rep1c_stop_table.py <k> [--md <stop_<k>k.md>] [--csv <scores.csv>] [--run <run>] [--folder <run folder>]
(--run and --folder: another run of the same layout, for a dry test of the script.)
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
RUN, SHA = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "e2c14843"
FOLDER = CF / "elisa_train" / RUN
OURS = [("run C (no L_rep)", "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", "e2c14843"),
        ("R32 (L_rep 1, width 192, 8 + 8 layers)",
         "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "8090b8a0")]
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
TS_RUNS = {"moirai_cov8h_d2z_32k": "Timestral 32k (moirai_cov8h_d2z_32k)",
           "moirai_cov8h_d2z_32k_conv3": "Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3)"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}   # the Timestral decode of score.py e2c14843
COMPARE = (32768, 8192, 1024)   # the contexts of the comparison (the brief)
STOPS = (10, 20, 40, 60, 80)
# The order of the orchestrator (2026-12-21, after the takeover): one line in each stop record and at the end.
OUTAGE = ("During the elisa outage (08:23 to 11:38 UTC, 2026-12-21), the stream drew 33 chunks again between steps "
          "10,400 and 10,600 (after the 10k save). Thus the chunk order differs from run C from there. The data mix and "
          "the flags stay the same.")


def ours(run, label, k, sha=SHA, folder=None):
    p = (folder or CF / run) / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt"
    if not p.is_file():
        return None
    t = p.read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in NOISE}
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


def timestral(family, k, context):
    """The line "all" and the 3 terms of a summary.csv of the Timestral scores, or None."""
    if context not in (8192, 32768):
        return None
    p = TS / (f"{family}-step{k * 1000}" + ("-ctx32768" if context == 32768 else "")) / "summary.csv"
    if not p.is_file():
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
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    p.add_argument("--run")
    p.add_argument("--folder")
    a = p.parse_args()
    k, run = a.k, a.run or RUN
    folder = Path(a.folder) if a.folder else (FOLDER if run == RUN else CF / run)
    me = {c: ours(run, LABELS[c], k, folder=folder) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{name} at {k}k", {c: ours(r, LABELS[c], k, sha) for c in LABELS}) for name, r, sha in OURS]
    refs += [(f"{name} at {k}k", {c: timestral(fam, k, c) for c in LABELS}) for fam, name in TS_RUNS.items()]
    lines = [f"**{k}k stop** of `{run}` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads "
             "of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the "
             f"positive pair removed (`--rep-positive constant`); the flags of run C `{OURS[0][1]}` with `--rep-weight 1 "
             "--rep-positive constant`, the Hub stream on elisa GPU 0). 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             OUTAGE, "",
             f"The decodes: the 3 runs of ours, the Timestral decode (score.py of {SHA}; R32: 8090b8a0, the same score.py); the "
             "Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192, and 32,768 at 80k only).", "",
             f"| Context | This run at {k}k | " + " | ".join(n for n, _ in refs) + " |",
             "|---|---|" + "---|" * len(refs)]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | " + " | ".join(fmt(r[c]) for _, r in refs) + " |")
    lines += ["", "This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 "
              "GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in COMPARE:
        for name, r in refs:
            if r[c] is None:
                continue
            for x in NOISE:
                d = me[c][x] - r[c][x]
                lines.append(f"| {c:,} | {name} | {x} | {me[c][x]:.4f} | {r[c][x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    rows = [(f"This run at {k}k, {c:,}", me[c]) for c in LABELS] + \
           [(f"{name}, {c:,}", r[c]) for name, r in refs for c in LABELS]
    for name, s in rows:
        if s is not None:
            lines.append(f"| {name} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    other = [(j, ours(run, LABELS[32768], j, folder=folder)) for j in STOPS if j != k]
    other = [(j, s) for j, s in other if s is not None]
    if other:
        lines += ["", "The full-context GM-MASE / GM-CRPS of the other scored stops of this run: " +
                  ", ".join(f"{j}k {s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}" for j, s in other) + "."]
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
        new = [{"run": run, "stop_k": k, "decode": LABELS[c], "score_sha": SHA, "gm_mase": me[c]["GM-MASE"],
                "gm_crps": me[c]["GM-CRPS"], "configs": 97,
                **{f"{t}_gm_{x}": me[c][t][i] for t in TERMS for i, x in enumerate(("mase", "crps"))}} for c in LABELS]
        order = ["ts", "ts_c8192", "ts_c1024"]
        out = sorted(keep + new, key=lambda r: (r["run"], int(r["stop_k"]), order.index(r["decode"])))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
