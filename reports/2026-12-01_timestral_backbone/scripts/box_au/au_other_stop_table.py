"""The table of one stop of another box that cf-513au scores (cf#513, the shared head queue of head_claims/README.md). at_stop_table.py of box_at
(cf-513at) with the label cf-513au. The text of at_stop_table.py: as_stop_table.py of box_as for the runs
of the head box. The brief: each stop_<k>k.md compares the run, at the same step, against its twin with no sphere ([E] against run C,
[E+Lrep] against [C] + L_rep, [S64] and [S128] against run C, blue and orange against run C) and against the Timestral runs
moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3, at the 3 contexts. The order 1 of the orchestrator (14:2x UTC): the 20k stop
of [C] + L_rep, with the references of its other stops (run C and R32, ar_stop_table.py of box_ar). Our scores: summary.txt of the
Timestral decode (labels ts, ts_c8192, ts_c1024) in the elisa folder $CF/<run>/ (the puller of the box). The Timestral runs: the
line "all" of summary.csv of score_runs_box of Timestral #25 (the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k
only). Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 at_stop_table.py <rep|e|el|s64|s128|blue|orange> <k> <local|hub> [--md <stop_<k>k.md>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
TWIN_SHA = "e2c14843"
C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
REP = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
R32 = "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
E = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BLUE = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
ORANGE = "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SHAPE = ("window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of "
         "1 to 64 patches (1,024 values), from scratch, the EMA ramp")
SMALL = ("window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, width {w} ({h} heads of 16), forecast blocks of "
         "1 to 64 patches (1,024 values), from scratch, the EMA ramp")
SPHERE = ("the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e "
          "and the query tokens not on the sphere")
BLUE_LOSS = "the loss of blue (`--loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5`)"
C_REF = ("run C (no sphere)", C, TWIN_SHA)
RUNS = {
    "rep": (REP, TWIN_SHA, f"[C] + L_rep: {SHAPE}, L_rep weight 1 with the positive pair removed; the flags of run C `{C}` with "
                           "`--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 to 25k (the Hub stream)",
            [("run C (no L_rep)", C, TWIN_SHA), ("R32 (L_rep 1, width 192, 8 + 8 layers)", R32, "8090b8a0")]),
    "e": (E, "f2c21236", f"[E] = [C] + the latent sphere: {SHAPE}, L_rep weight 0; {SPHERE}; the flags of [C] `{C}` with "
                         "`--latent-sphere true`; the trainer on cf-513as", [("[C] (no sphere)", C, TWIN_SHA)]),
    "el": (EL, "f2c21236", f"[E+Lrep] = [C] + L_rep + the latent sphere: {SHAPE}, L_rep weight 1 with the positive pair removed; "
                           f"{SPHERE}; the flags of [C] + L_rep `{REP}` with `--data-root /workspace/gift --latent-sphere true`; "
                           "the trainer on cf-513as", [("[C] + L_rep (no sphere)", REP, TWIN_SHA)]),
    "s64": (S64, "f2c21236", f"[S64] = the recipe of run C at a small size: {SMALL.format(w=64, h=4)}, L_rep weight 0; {SPHERE}; "
                             "the trainer on elisa GPU 0 (the Hub stream){after}", [C_REF]),
    "s128": (S128, "f2c21236", f"[S128] = the recipe of run C at a small size: {SMALL.format(w=128, h=8)}, L_rep weight 0; "
                               f"{SPHERE}; the trainer on cf-513ar (the local copy)", [C_REF]),
    "blue": (BLUE, "f2c21236", f"blue with the latent sphere: {SHAPE}; the flags of run C `{C}` with {BLUE_LOSS} and "
                               f"`--latent-sphere true`; {SPHERE}; the trainer on cf-513ar", [C_REF]),
    "orange": (ORANGE, "f2c21236", f"orange with the latent sphere: {SHAPE}; the flags of blue with the sphere `{BLUE}` with "
                                   f"`--forecast-negatives matched --representation-pair false`; {SPHERE}; the trainer on "
                                   "cf-513ar", [C_REF]),
}
DATA = {"local": "the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)",
        "hub": "the Hub stream (no `--data-root`, 4 chunks in flight; the batches are those of the local copy)"}
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
TS_RUNS = {"moirai_cov8h_d2z_32k": "Timestral 32k (moirai_cov8h_d2z_32k)",
           "moirai_cov8h_d2z_32k_conv3": "Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3)"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
STOPS = (10, 20, 40, 60, 80)
REP_NOTE = ("[C] + L_rep read the Hub stream on elisa to its 25k save, then the local copy of cf-513ar. Its chunk order differs "
            "from [C] from step 10,400 on (the elisa outage drew 33 chunks again) and from its resume at 25k. The data mix and "
            "the flags stay the same.")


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
    p.add_argument("data", choices=sorted(DATA))
    p.add_argument("--md")
    a = p.parse_args()
    k = a.k
    run, sha, text, twins = RUNS[a.which]
    # [S64]: the trainer moved to cf-513ar at 16:0x UTC (a resume from its 20k pair, the order of the orchestrator).
    text = text.replace("{after}", "" if k <= 20 else " to its 20k save, then on cf-513ar (a resume from the 20k pair)")
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{name} at {k}k", {c: ours(trun, LABELS[c], k, tsha) for c in LABELS}) for name, trun, tsha in twins]
    refs += [(f"{name} at {k}k", {c: timestral(fam, k, c) for c in LABELS}) for fam, name in TS_RUNS.items()]
    lines = [f"**{k}k stop** of `{run}` ({text}; the head and the scores on cf-513au, the head on {DATA[a.data]}). 97 configs, "
             "GM-MASE / GM-CRPS. Lower is better.", ""]
    if a.which in ("rep", "el"):
        lines += [REP_NOTE, ""]
    twin_codes = ", ".join(sorted({f"{n.split(' (')[0]}: score.py of {s}" for n, _, s in twins}))
    lines += [f"The decodes: this run, the Timestral decode with score.py of {sha} (train_head.py of {sha}, D2Z 15k); {twin_codes}, "
              "the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at "
              "each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.", "",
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


if __name__ == "__main__":
    main()
