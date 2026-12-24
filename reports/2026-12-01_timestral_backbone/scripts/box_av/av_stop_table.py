"""The table of one stop of [F] or [F+Lrep] on cf-513av (cf#513, run_box_av_f_brief.md). as_stop_table.py of box_as for 2 runs:
  - f: [F] = `timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([E] at width 512 with muP
    based on [E]). Its reference: [E] at the same step.
  - frep: [F+Lrep] = `timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k` ([E+Lrep] at width
    512 with muP based on [E]). Its reference: [E+Lrep] at the same step.
The brief: each stop_<k>k.md compares the run at the same step with [E] or [E+Lrep] and with the Timestral runs of width 256 (6 and 12
layers: moirai_cov8h_d2z_32k_conv3_flip_w256_6l and moirai_cov8h_d2z_32k_conv3_flip_w256_12l), at the 3 contexts. Our scores:
summary.txt of the Timestral decode (labels ts, ts_c8192, ts_c1024) in the elisa folder $CF/<run>/ (the puller of the box). The
score code of this run is the code of its trainer at the stop (the argument sha), that of [E] and [E+Lrep] f2c21236. The Timestral
runs: the line "all" of summary.csv of score_runs_box of Timestral #25 (the contexts 8,192, 32,768 and 1,024 at each of the 5
stops). Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
  - bn: [BN] = `timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (blue with the sphere and
    no representation pair, the third trainer of the order of about 12:00 UTC). Its reference: blue with the sphere at the same step.
    python3 av_stop_table.py <f|frep|bn> <k> <sha8 of the score code> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
TWIN_SHA = "f2c21236"
E = "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
R0 = "timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
R1 = "timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k"
SHAPE = ("window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 512 (8 heads of 64), forecast blocks of "
         "1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere")
MUP = ("muP based on [E]: `--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` (the "
       "attention scale sqrt(32) / 64, the rate 5e-4 and the weight decay 0.2 for most hidden weights)")
RUNS = {
    "f": (R0, f"[F] = [E] at width 512 with {MUP}: {SHAPE}, L_rep weight 0; the flags of [E] `{E}` with `--width 512` and the 5 "
              "muP flags; the trainer, the head and the scores on cf-513av", ("[E] (width 256)", E)),
    "frep": (R1, f"[F+Lrep] = [E+Lrep] at width 512 with {MUP}: {SHAPE}, L_rep weight 1 with the positive pair removed; the "
                 f"flags of [E+Lrep] `{EL}` with `--width 512` and the 5 muP flags; the trainer, the head and the scores on "
                 "cf-513av", ("[E+Lrep] (width 256)", EL)),
}
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
BN = "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SHAPE256 = ("window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of "
            "1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere")
# The third trainer of cf-513av (the order of the user of about 12:00 UTC): blue with the sphere and no representation pair. Its
# reference: blue with the sphere (cf-513ar, its scores with score.py of f2c21236). Its stops: 10k, 20k, 40k and 80k.
RUNS["bn"] = (BN, f"[BN] = blue with the sphere and no representation pair: {SHAPE256}; the loss of the blue contrastive run "
                  f"(tau 2.5, contrastive weight 20) with `--representation-pair false`; the flags of blue with the sphere `{BS}` "
                  "with `--representation-pair false` (and the Hub stream); code f2c21236; the trainer, the head and the scores on "
                  "cf-513av", ("blue with the sphere", BS))
# The ablation rows and the other runs whose heads run on the boxes of this runner (the orders of the orchestrator of 2026-12-22
# 20:25 UTC to 2026-12-23 02:05 UTC). Their reference: [E+Lrep] or blue with the sphere only (no Timestral run), at the same step.
# [L9] at 130k: [E+Lrep] at 80k (the end of its D2Z schedule).
A6 = EL + "_ab06_gru"
A10 = EL + "_ab10_dropout01"
C0 = BS + "_abC0_seed2"
C3 = BS + "_abC0_seed3"
L9 = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
RUNS["gru"] = (A6, f"row 6 of the L_align ablation: the FLAGS of [E+Lrep] `{EL}` with `--patch-embedding gru` (code 3f352926: "
                   "the GRU reads the missing-value flags), the trainer on cf-513bb", ("[E+Lrep]", EL))
RUNS["drop"] = (A10, f"row 10 of the L_align ablation: the FLAGS of [E+Lrep] `{EL}` with `--dropout 0.1` (code df669ea0: the "
                     "fused attention kernel with dropout), the trainer on cf-513bc", ("[E+Lrep]", EL))
RUNS["c0s2"] = (C0, f"row C0 of the seed band: the FLAGS of blue with the sphere `{BS}` with `--seed 2` (code f2c21236), the "
                    "trainer on cf-513be", ("blue with the sphere (seed 1)", BS))
RUNS["c0s3"] = (C3, f"row C0 of the seed band: the FLAGS of blue with the sphere `{BS}` with `--seed 3` (code f2c21236), the "
                    "trainer on cf-513bh", ("blue with the sphere (seed 1)", BS))
RUNS["l9"] = (L9, f"[L9]: the FLAGS of [E+Lrep] `{EL}` with 9 encoder and 9 forecaster layers, muP based on [E] (`--mup true "
                  "--mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1`: the branch scale 6/9, no "
                  "attention scale at width 256) and D2Z to 130k (`--steps 130000`), code df669ea0, the trainer on cf-513bd",
               ("[E+Lrep]", EL))
ROWS = {"gru", "drop", "c0s2", "c0s3", "l9"}
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
TS_RUNS = {"moirai_cov8h_d2z_32k_conv3_flip_w256_6l": "Timestral w256 6 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_6l)",
           "moirai_cov8h_d2z_32k_conv3_flip_w256_12l": "Timestral w256 12 layers (moirai_cov8h_d2z_32k_conv3_flip_w256_12l)"}
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
STOPS = (10, 20, 40, 60, 80, 130)   # the stops with no score are left out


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
    p.add_argument("--box", default="cf-513av", help="the box of the head and the scores (the rows)")
    a = p.parse_args()
    k, sha = a.k, a.sha
    run, text, (twin_name, twin) = RUNS[a.which]
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    tk = min(k, 80)   # [L9] at 130k: the reference at 80k
    refs = [(f"{twin_name} at {tk}k", {c: ours(twin, LABELS[c], tk, TWIN_SHA) for c in LABELS})]
    if a.which in ROWS:
        text = f"{text}, the head and the scores on {a.box}"
    else:
        refs += [(f"{name} at {k}k", {c: timestral(fam, k, c) for c in LABELS}) for fam, name in TS_RUNS.items()]
    lines = [f"**{k}k stop** of `{run}` ({text}). 97 configs, GM-MASE / GM-CRPS. Lower is better.", ""]
    ts_note = "" if a.which in ROWS else ("; the Timestral runs, their own scores (score_runs_box of Timestral #25, the 3 contexts "
                                          "at each stop)")
    lines += [f"The decodes: this run, the Timestral decode with score.py of {sha} (the code of its trainer at this stop); "
              f"{twin_name.split(' (')[0]}, the Timestral decode with score.py of {TWIN_SHA}{ts_note}. n/a: no score at this step.", "",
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
