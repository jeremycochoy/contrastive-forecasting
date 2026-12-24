"""The table of one stop of a run of cf-513ar (cf#513, run_box_ar_brief.md). The text of rep1c_stop_table.py of w32k_c_rep1c,
for 3 runs:
  - rep1c: `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep: run C with
    `--rep-weight 1 --rep-positive constant`, the Hub stream, the trainer on elisa GPU 0, the heads and the scores on cf-513ar).
    References (the box brief): run C, R32 and the Timestral runs moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3. The
    line of the 33 chunks drawn again at steps 10,400 to 10,600 (the elisa outage).
  - blue: `timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k` (run C with the loss of blue).
    References (run_w32k_c_blue_elisa_brief.md): run C, [C] + L_rep and the 2 Timestral runs.
  - orange: `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k` (blue with
    `--forecast-negatives matched --representation-pair false`). References: run C, [C] + L_rep, blue and the 2 Timestral runs.
Code e2c14843 for the training (blue, orange, [C] + L_rep), the heads and the scores (R32: scores of 8090b8a0, the same
score.py). Our scores: summary.txt of the Timestral decode (labels ts, ts_c8192, ts_c1024) in the elisa folder $CF/<run>/
(the puller of the box). The Timestral runs: the line "all 97 configs" of summary.csv of score_runs_box of Timestral #25 (the
context 8,192 at each step, 32,768 at 80k only, no context 1,024). Noise thresholds of the report: 0.0186 GM-MASE,
0.0105 GM-CRPS. Lower is better.
    python3 ar_stop_table.py <rep1c|blue|orange|blue_sphere|orange_sphere|s64|e|el|s128> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
SHA = "e2c14843"
C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
R32 = "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
REP = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
BLUE = "timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k"
ORANGE = "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
OS = "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SPHERE_SHA = "f2c21236"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SHAPE = ("window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of "
         "1 to 64 patches (1,024 values), from scratch, the EMA ramp")
RUNS = {
    "rep1c": (REP, f"[C] + L_rep: {SHAPE}, L_rep weight 1 with the positive pair removed; the flags of run C `{C}` with "
                   "`--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 (the Hub stream), the head and the "
                   "scores on cf-513ar",
              [("run C (no L_rep)", C, SHA), ("R32 (L_rep 1, width 192, 8 + 8 layers)", R32, "8090b8a0")]),
    "blue": (BLUE, f"blue: {SHAPE}; the flags of run C `{C}` with the loss of the blue contrastive run (`--loss contrastive "
                   "--contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5`, no `--rep-weight`); the local copy, "
                   "the trainer, the head and the scores on cf-513ar",
             [("run C (no L_rep)", C, SHA), ("[C] + L_rep", REP, SHA)]),
    "orange": (ORANGE, f"orange: {SHAPE}; the flags of blue `{BLUE}` with `--forecast-negatives matched "
                       "--representation-pair false` (the loss of orange); the local copy, the trainer, the head and the "
                       "scores on cf-513ar",
               [("run C (no L_rep)", C, SHA), ("[C] + L_rep", REP, SHA), ("blue", BLUE, SHA)]),
    # The sphere runs (the order of the user of about 13:5x UTC): code f2c21236 for the training, the heads and the scores.
    "blue_sphere": (BS, f"blue with the latent sphere: {SHAPE}; the flags of blue `{BLUE}` with `--latent-sphere true` (code "
                        "f2c21236: the forecaster reads h at the norm 16 and gives f at this norm); the local copy, the trainer, "
                        "the head and the scores on cf-513ar",
                    [("run C (no L_rep)", C, SHA), ("[C] + L_rep", REP, SHA)]),
    "orange_sphere": (OS, f"orange with the latent sphere: {SHAPE}; the flags of orange `{ORANGE}` with `--latent-sphere true` "
                          "(code f2c21236); the local copy, the trainer, the head and the scores on cf-513ar",
                      [("run C (no L_rep)", C, SHA), ("[C] + L_rep", REP, SHA), ("blue with the sphere", BS, SPHERE_SHA)]),
}
RUNS["s64"] = (S64, "[S64] = the recipe of run C at a small size: window 32,768, batch 64, 3 encoder and 3 forecaster layers, "
                   "patch 16, width 64 (4 heads of 16), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA "
                   "ramp, no L_rep, the latent sphere (code f2c21236); the trainer on elisa to 20k, then on cf-513ar (the local "
                   "copy); the head and the scores on cf-513ar (the references of the 10k record of cf-513at)",
               [("run C (no sphere)", C, SHA)])
E = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SPH = "the latent sphere (code f2c21236)"
# The runs of the other boxes (the shared head queue of head_claims/README.md): the references of their own stop tables.
RUNS["e"] = (E, f"[E] = [C] + the latent sphere: {SHAPE}, L_rep weight 0, {SPH}; the trainer on cf-513as, the head and the scores "
                "on cf-513ar (the shared head queue)", [("[C] (no sphere)", C, SHA)])
RUNS["el"] = (EL, f"[E+Lrep] = [C] + L_rep + the latent sphere: {SHAPE}, L_rep weight 1 with the positive pair removed, {SPH}; the "
                  "trainer on cf-513as, the head and the scores on cf-513ar (the shared head queue)", [("[C] + L_rep (no sphere)", REP, SHA)])
RUNS["s128"] = (S128, "[S128] = the recipe of run C at width 128: window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch "
                      f"16, width 128 (8 heads of 16), forecast blocks of 1 to 64 patches, from scratch, the EMA ramp, no L_rep, {SPH}; "
                      "the trainer on cf-513au, the head and the scores on cf-513ar (the shared head queue)", [("run C (no sphere)", C, SHA)])
RUN_SHA = {BS: SPHERE_SHA, OS: SPHERE_SHA, S64: SPHERE_SHA, E: SPHERE_SHA, EL: SPHERE_SHA, S128: SPHERE_SHA}   # the score code of a run, e2c14843 when not here
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
TS_RUNS = {"moirai_cov8h_d2z_32k": "Timestral 32k (moirai_cov8h_d2z_32k)",
           "moirai_cov8h_d2z_32k_conv3": "Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3)"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
STOPS = (10, 20, 40, 60, 80)
OUTAGE = ("During the elisa outage (08:23 to 11:38 UTC, 2026-12-21), the stream of [C] + L_rep drew 33 chunks again between "
          "steps 10,400 and 10,600 (after the 10k save). Thus its chunk order differs from run C from there. The data mix "
          "and the flags stay the same.")


def ours(run, label, k, sha=SHA):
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
    """The line "all" and the 3 terms of a summary.csv of the Timestral scores, or None. The context 8,192: no suffix.
    32,768 and 1,024: the folders -ctx32768 and -ctx1024 (only some steps have them)."""
    suffix = {8192: "", 32768: "-ctx32768", 1024: "-ctx1024"}.get(context)
    if suffix is None:
        return None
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
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k = a.k
    run, text, refs_ours = RUNS[a.which]
    sha = RUN_SHA.get(run, SHA)
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{name} at {k}k", {c: ours(r, LABELS[c], k, sha) for c in LABELS}) for name, r, sha in refs_ours]
    refs += [(f"{name} at {k}k", {c: timestral(fam, k, c) for c in LABELS}) for fam, name in TS_RUNS.items()]
    lines = [f"**{k}k stop** of `{run}` ({text}). 97 configs, GM-MASE / GM-CRPS. Lower is better.", ""]
    if a.which == "rep1c":
        lines += [OUTAGE, ""]
    lines += [f"The decodes: our runs, the Timestral decode (score.py of {sha}; R32: 8090b8a0, the sphere runs: f2c21236, the same "
              "score.py for a backbone with no sphere); the Timestral "
              "runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at "
              "some steps). n/a: no score at this step.", "",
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
