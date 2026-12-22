"""The table of one stop of a sphere run of cf-513as (cf#513, run_box_as_sphere_brief.md). ar_stop_table.py of box_ar for 2 runs:
  - c: [E] = `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + the latent sphere: the
    flags of [C] with `--latent-sphere true`). Its twin with no sphere: [C].
  - rep: [E+Lrep] = `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep + the sphere:
    the flags of [C] + L_rep with `--data-root /workspace/gift --latent-sphere true`). Its twin with no sphere: [C] + L_rep.
The brief: each stop_<k>k.md compares the run, at the same step, against its twin with no sphere and against the Timestral runs
moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3, at the 3 contexts. Code of the sphere commit for the training, the heads
and the scores of the sphere runs. The twins: e2c14843. Our scores: summary.txt of the Timestral decode (labels ts, ts_c8192,
ts_c1024) in the elisa folder $CF/<run>/ (the puller of the box). The Timestral runs: the line "all" of summary.csv of
score_runs_box of Timestral #25 (the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). Noise thresholds of the
report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 as_stop_table.py <c|rep> <k> <sha8 of the sphere commit> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
TWIN_SHA = "e2c14843"
C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
REP = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
R0 = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
R1 = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SHAPE = ("window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of "
         "1 to 64 patches (1,024 values), from scratch, the EMA ramp")
SPHERE = ("the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e "
          "and the query tokens not on the sphere")
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
OS = "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SMALL = ("window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, forecast blocks of 1 to 64 patches (1,024 "
         "values), from scratch, the EMA ramp, L_rep weight 0, the latent sphere")
RUNS = {
    "c": (R0, f"[E] = [C] + the latent sphere: {SHAPE}, L_rep weight 0; {SPHERE}; the flags of [C] `{C}` with "
              "`--latent-sphere true`; the trainer, the head and the scores on cf-513as", ("[C] (no sphere)", C)),
    "rep": (R1, f"[E+Lrep] = [C] + L_rep + the latent sphere: {SHAPE}, L_rep weight 1 with the positive pair removed; {SPHERE}; the flags "
                f"of [C] + L_rep `{REP}` with `--data-root /workspace/gift --latent-sphere true`; the trainer, the head and the "
                "scores on cf-513as", ("[C] + L_rep (no sphere)", REP)),
    # The stops of the runs of other boxes that cf-513as scores (the shared head queue, head_claims/README.md). The twin: run C.
    "s64": (S64, f"[S64]: {SMALL}, width 64 (4 heads of 16); the trainer on elisa, the head and the scores of this stop on "
                 "cf-513as (the shared head queue)", ("[C] (width 256, 6 + 6 layers, no sphere)", C)),
    "s128": (S128, f"[S128]: {SMALL}, width 128 (8 heads of 16); the trainer on cf-513au, the head and the scores of this "
                   "stop on cf-513as (the shared head queue)", ("[C] (width 256, 6 + 6 layers, no sphere)", C)),
    "blue_sphere": (BS, f"blue + the latent sphere: {SHAPE}; the loss of the blue contrastive run; the trainer on cf-513ar, "
                        "the head and the scores of this stop on cf-513as (the shared head queue)", ("[C] (no sphere)", C)),
    "orange_sphere": (OS, f"orange + the latent sphere: {SHAPE}; the loss of the orange contrastive run; the trainer on "
                          "cf-513ar, the head and the scores of this stop on cf-513as (the shared head queue)",
                      ("[C] (no sphere)", C)),
}
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
TS_RUNS = {"moirai_cov8h_d2z_32k": "Timestral 32k (moirai_cov8h_d2z_32k)",
           "moirai_cov8h_d2z_32k_conv3": "Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3)"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
STOPS = (10, 20, 40, 60, 80)
REP_NOTE = ("The twin [C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order "
            "differs from [C] (and from this run) from step 10,400 on (the elisa outage drew 33 chunks again) and from its "
            "resume at 25k. The data mix and the flags stay the same.")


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
    suffix = {8192: "", 32768: "-ctx32768", 1024: "-ctx1024"}[context]
    p = TS / f"{family}-step{k * 1000}{suffix}" / "summary.csv"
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
    p.add_argument("sha")
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k, sha = a.k, a.sha
    run, text, (twin_name, twin) = RUNS[a.which]
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{twin_name} at {k}k", {c: ours(twin, LABELS[c], k, TWIN_SHA) for c in LABELS})]
    refs += [(f"{name} at {k}k", {c: timestral(fam, k, c) for c in LABELS}) for fam, name in TS_RUNS.items()]
    lines = [f"**{k}k stop** of `{run}` ({text}). 97 configs, GM-MASE / GM-CRPS. Lower is better.", ""]
    if a.which == "rep":
        lines += [REP_NOTE, ""]
    lines += [f"The decodes: this run, the Timestral decode with score.py of the sphere commit {sha}; its twin, the Timestral "
              f"decode with score.py of {TWIN_SHA}; the Timestral runs, their own scores (score_runs_box of Timestral #25: the "
              "context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.", "",
              f"| Context | This run at {k}k | " + " | ".join(n for n, _ in refs) + " |",
              "|---|---|" + "---|" * len(refs)]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | " + " | ".join(fmt(r[c]) for _, r in refs) + " |")
    lines += ["", "This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 "
              "GM-MASE, 0.0105 GM-CRPS.", "",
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
    other = [(j, ours(run, LABELS[32768], j, sha)) for j in STOPS if j != k]
    other = [(j, s) for j, s in other if s is not None]
    if other:
        lines += ["", "The full-context GM-MASE / GM-CRPS of the other scored stops of this run: " +
                  ", ".join(f"{j}k {s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}" for j, s in other) + "."]
    out_text = "\n".join(lines) + "\n"
    print(out_text, end="")
    if a.md:
        Path(a.md).write_text(out_text)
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
        rows_out = sorted(keep + new, key=lambda r: (r["run"], int(r["stop_k"]), order.index(r["decode"])))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)


if __name__ == "__main__":
    main()
