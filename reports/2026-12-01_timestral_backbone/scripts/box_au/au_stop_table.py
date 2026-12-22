"""The record of one stop of [S64] or [S128] that the box cf-513au scores (cf#513, run_box_au_small_brief.md): at_stop_table.py of box_at
with the references of the brief: "stop_<k>k.md: the run against run C and the other small run at the same step". Our scores:
summary.txt of the Timestral decode (labels ts, ts_c8192, ts_c1024 = the contexts 32,768, 8,192, 1,024) in the elisa folder
$CF/<run>/eval/<k>k/ (the pullers). Run C scores with score.py of e2c14843, the small runs with score.py of f2c21236. Noise thresholds of
the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better. With --csv, the script also writes the scores.csv of the run (all scored
stops on elisa, the columns of the scores.csv of run C).
    python3 au_stop_table.py <s64|s128> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
SHA = "f2c21236"
C_SHA = "e2c14843"
SMALL = ("the recipe of run C at width {w} ({h} heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, "
         "forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context "
         "latents that the forecaster reads and its output f at the norm sqrt({w}) = {r}, after SIGReg; e and the query tokens not on "
         "the sphere)")
RUNS = {
    "s64": (S64, "[S64]", SMALL.format(w=64, h=4, r="8") + "; the trainer on elisa GPU 0 to 20k (the Hub stream), then on cf-513ar "
                                                           "(a resume from the 20k pair, the local copy)", ("[S128]", S128, SHA)),
    "s128": (S128, "[S128]", SMALL.format(w=128, h=8, r="11.31") + "; the trainer on cf-513au GPU 0 (the local copy)",
             ("[S64]", S64, SHA)),
}
C_TEXT = "run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere)"
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}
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


def fmt(s):
    return "n/a" if s is None else f"{s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}"


def verdict(d, x):
    return "within noise" if abs(d) <= NOISE[x] else ("better" if d < 0 else "worse")


def write_csv(run, path):
    rows = []
    for k in STOPS:
        for label in LABELS.values():
            s = ours(run, label, k, SHA)
            if s is not None:
                rows.append([run, k, label, SHA, s["GM-MASE"], s["GM-CRPS"], 97] + [v for t in TERMS for v in s[t]])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs"] +
                   [f"{t}_gm_{x}" for t in TERMS for x in ("mase", "crps")])
        w.writerows(rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=sorted(RUNS))
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k = a.k
    run, name, text, (oname, orun, osha) = RUNS[a.which]
    me = {c: ours(run, LABELS[c], k, SHA) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{C_TEXT} at {k}k", {c: ours(C, LABELS[c], k, C_SHA) for c in LABELS}),
            (f"{oname} at {k}k", {c: ours(orun, LABELS[c], k, osha) for c in LABELS})]
    short = ["run C", oname]
    lines = [f"**{k}k stop** of `{run}` ({name} = {text}; the head and the scores on cf-513au, the head on the local copy of "
             "GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             f"The decodes: the Timestral decode for all runs; {name} and {oname} with train_head.py and score.py of {SHA} (D2Z 15k); "
             f"run C with score.py of {C_SHA}. n/a: no score of this run at this step yet.", "",
             f"| Context | {name} at {k}k | " + " | ".join(n for n, _ in refs) + " |",
             "|---|---|" + "---|" * len(refs)]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | " + " | ".join(fmt(r[c]) for _, r in refs) + " |")
    lines += ["", f"{name} minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in LABELS:
        for (n, r), sn in zip(refs, short):
            if r[c] is None:
                continue
            for x in NOISE:
                d = me[c][x] - r[c][x]
                lines.append(f"| {c:,} | {sn} at {k}k | {x} | {me[c][x]:.4f} | {r[c][x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    rows = [(f"{name} at {k}k, {c:,}", me[c]) for c in LABELS] + \
           [(f"{sn} at {k}k, {c:,}", r[c]) for (_, r), sn in zip(refs, short) for c in LABELS]
    for n, s in rows:
        if s is not None:
            lines.append(f"| {n} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    other = [(j, ours(run, LABELS[32768], j, SHA)) for j in STOPS if j != k]
    other = [(j, s) for j, s in other if s is not None]
    if other:
        lines += ["", f"The full-context GM-MASE / GM-CRPS of the other scored stops of {name}: " +
                  ", ".join(f"{j}k {s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}" for j, s in other) + "."]
    out_text = "\n".join(lines) + "\n"
    print(out_text, end="")
    if a.md:
        Path(a.md).write_text(out_text)
    if a.csv:
        print(f"scores.csv: {write_csv(run, a.csv)} rows")


if __name__ == "__main__":
    main()
