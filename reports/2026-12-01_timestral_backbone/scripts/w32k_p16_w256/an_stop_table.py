"""The table of one stop of a run of cf-513an (cf#513, w32k_stop_table.py of w32k_ramp for these runs):
  - A (run_w32k_p16_brief.md): the flags of run 1 (timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k)
    with --patch 16 in place of --patch 32 (window 32,768, batch 64, 6 + 6 layers as run 1, L_rep weight 0, the EMA ramp).
    The first plan had 8 + 8 layers: the orchestrator changed it at about 10:05 UTC. Code 8090b8a0.
  - B (run_w32k_w256_brief.md): the flags of run 1 with --width 256 in place of --width 192 (8 heads of 32, patch 32).
    Code e2c14843: its kernels of all heads take the head size 32, and its score.py is that of 8090b8a0.
  - C (run_w32k_C_brief.md): the flags of run 1 with --patch 16, --width 256 and --forecast-block 64 (forecast blocks of 1 to
    64 patches of 16 values: 1,024 values, the block of Timestral 32k). Code e2c14843. The table of C also gives runs A and B.
  - R (run_w32k_red_brief.md, R32): the flags of red (timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k) with
    --window 32768 --batch-size 64 --forecast-block 64. Code c74fa6a4, scores 8090b8a0. Its table gives red (at 8,192, the
    window of red, and at 1,024), runs A and C and the 2 Timestral runs, not run 1 (the brief).
The references at the same step (the brief, "Records and checks"):
  - the Timestral runs moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3 (the line "all 97 configs" of summary.csv of
    score_runs_box of Timestral #25), at the contexts 32,768 (step 80,000 only: the folder -ctx32768) and 8,192.
  - run 1 (the same recipe at patch 32), at the contexts 32,768, 8,192 and 1,024 (its scores of
    score.py 8090b8a0 with the Timestral decode, the same labels).
Our scores: the summary.txt of the scores of the Timestral decode (score.py of the code of the run, the labels ts, ts_c8192
and ts_c1024) in the elisa folder of the run (one head a stop: 256 rows of 32,768 values, D2Z 15k). Noise thresholds of the
report: 0.0186 GM-MASE, 0.0105 GM-CRPS. The stop rule of the brief: at 60k, a full-context GM-MASE more than 0.0186
above the best earlier stop of the run. Lower is better.
    python3 an_stop_table.py <A|B> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>] [--run <run> --sha <sha8>]
(--run and --sha: another run of the same layout in place of the run, for a dry test of the script.)
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
RUN1, SHA1 = "timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k", "8090b8a0"
RUNS = {
    "A": dict(run="timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k", sha="8090b8a0",
              what="window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 192 (8 heads of 24), from "
                   "scratch, the EMA ramp, L_rep weight 0; the flags of run 1 with `--patch 16` in place of `--patch 32`"),
    "B": dict(run="timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k", sha="e2c14843",
              what="window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), from "
                   "scratch, the EMA ramp, L_rep weight 0; the flags of run 1 with `--width 256` in place of `--width 192`"),
    "C": dict(run="timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", sha="e2c14843",
              what="window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast "
                   "blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 with "
                   "`--patch 16 --width 256 --forecast-block 64`"),
    "R": dict(run="timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", sha="8090b8a0",
              what="window 32,768, batch 64, 8 encoder and 8 forecaster layers, patch 16, width 192, forecast blocks of 1 to 64 "
                   "patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of red "
                   "`timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 "
                   "--forecast-block 64`"),
}
RED = "timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k"
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
TS_RUNS = {"moirai_cov8h_d2z_32k": "Timestral 32k (moirai_cov8h_d2z_32k)",
           "moirai_cov8h_d2z_32k_conv3": "Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3)"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}   # the Timestral decode of score.py 8090b8a0
STOPS = (10, 20, 40, 60, 80)


def ours(run, label, k, sha):
    p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt"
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
    p.add_argument("which", choices=sorted(RUNS))
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    p.add_argument("--run")
    p.add_argument("--sha")
    a = p.parse_args()
    k, conf = a.k, RUNS[a.which]
    run, sha = a.run or conf["run"], a.sha or conf["sha"]
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{name} at {k}k", {c: timestral(fam, k, c) for c in LABELS}) for fam, name in TS_RUNS.items()]
    if a.which == "R":   # run_w32k_red_brief.md: red (its full context is 8,192), runs A and C, and not run 1
        refs.append((f"red (window 8,192) at {k}k", {32768: None, 8192: ours(RED, "ts", k, SHA1), 1024: ours(RED, "ts_c1024", k, SHA1)}))
        for key, name in (("A", "run A (patch 16)"), ("C", "run C (w256, p16, block 64)")):
            refs.append((f"{name} at {k}k", {c: ours(RUNS[key]["run"], LABELS[c], k, RUNS[key]["sha"]) for c in LABELS}))
    else:
        refs.append((f"run 1 (patch 32, width 192) at {k}k", {c: ours(RUN1, LABELS[c], k, SHA1) for c in LABELS}))
    if a.which == "C":   # run_w32k_C_brief.md: also runs A and B at the same step
        for key, name in (("A", "run A (patch 16)"), ("B", "run B (width 256)")):
            refs.append((f"{name} at {k}k", {c: ours(RUNS[key]["run"], LABELS[c], k, RUNS[key]["sha"]) for c in LABELS}))
    what = conf["what"] if a.which == "R" else conf["what"].replace("run 1", f"run 1 `{RUN1}`")
    lines = [f"**{k}k stop** of `{run}` ({what}). 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             f"The decodes: this run and run 1, the Timestral decode (score.py of {sha} and of {SHA1}, `--decode timestral`); the Timestral "
             "runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).", "",
             f"| Context | This run at {k}k | " + " | ".join(n for n, _ in refs) + " |",
             "|---|---|" + "---|" * len(refs)]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | " + " | ".join(fmt(r[c]) for _, r in refs) + " |")
    lines += ["", "This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in LABELS:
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
    earlier = [(j, ours(run, LABELS[32768], j, sha)) for j in STOPS if j < k]
    earlier = [(j, s) for j, s in earlier if s is not None]
    if earlier:
        j, best = min(earlier, key=lambda t: t[1]["GM-MASE"])
        d = me[32768]["GM-MASE"] - best["GM-MASE"]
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
        new = [{"run": run, "stop_k": k, "decode": LABELS[c], "score_sha": sha, "gm_mase": me[c]["GM-MASE"],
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
