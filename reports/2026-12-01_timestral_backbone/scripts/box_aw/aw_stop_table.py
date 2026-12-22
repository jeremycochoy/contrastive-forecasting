"""The table of one stop of [SC64] or [SC128b] on cf-513aw (cf#513, run_box_aw_blue_small_brief.md). av_stop_table.py of box_av for
2 runs, with the references of this brief:
  - sc64: [SC64] = `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (blue with the sphere at
    width 64, 4 heads of 16, 3 + 3 layers). Its references: [S64] (the same size, L_align) and blue with the sphere (width 256).
  - sc128b: [SC128b] = `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (blue with the sphere
    at width 128, 4 heads of 32, 3 + 3 layers). Its references: [S128] (width 128 and 3 + 3 layers, L_align, but 8 heads of 16) and
    blue with the sphere (width 256).
The brief: each stop_<k>k.md compares the run at the same step with [S64] or [S128] (same size, L_align) and with blue with the
sphere (width 256), at the 3 contexts. The scores: summary.txt of the Timestral decode (labels ts, ts_c8192, ts_c1024) in the elisa
folder $CF/<run>/ (the pullers of the boxes), all with score.py of f2c21236. Noise thresholds of the report: 0.0186 GM-MASE, 0.0105
GM-CRPS. Lower is better.
    python3 aw_stop_table.py <sc64|sc128b> <k> <sha8 of the score code> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
REF_SHA = "f2c21236"
BS = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S64 = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
S128 = "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
R0 = "timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
R1 = "timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
COMMON = ("window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the "
          "latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h)")
RUNS = {
    "sc64": (R0, f"[SC64] = blue with the sphere at width 64 (4 heads of 16) and 3 + 3 layers: {COMMON}. The flags of blue with the "
                 f"sphere `{BS}` with the size flags of [S64] and the Hub stream. The trainer, the head and the scores on cf-513aw",
             [("[S64] (the same size, L_align)", S64), ("blue with the sphere (width 256, 6 + 6 layers)", BS)]),
    "sc128b": (R1, f"[SC128b] = blue with the sphere at width 128 (4 heads of 32) and 3 + 3 layers: {COMMON}. The flags of blue with "
                   f"the sphere `{BS}` with `--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3` and the Hub stream. The "
                   "trainer, the head and the scores on cf-513aw",
               [("[S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16)", S128), ("blue with the sphere (width 256, 6 + 6 layers)", BS)]),
}
HEADS_NOTE = {"sc128b": "[SC128b] differs from [S128] also in the heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC: "
                        "the tuned kernel of head size 32)."}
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=sorted(RUNS))
    p.add_argument("k", type=int)
    p.add_argument("sha")
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k, sha = a.k, a.sha
    run, text, ref_runs = RUNS[a.which]
    me = {c: ours(run, LABELS[c], k, sha) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"{name} at {k}k", {c: ours(r, LABELS[c], k, REF_SHA) for c in LABELS}) for name, r in ref_runs]
    lines = [f"**{k}k stop** of `{run}` ({text}). 97 configs, GM-MASE / GM-CRPS. Lower is better.", ""]
    if a.which in HEADS_NOTE:
        lines += [HEADS_NOTE[a.which], ""]
    lines += [f"The decodes: the Timestral decode with score.py of {sha} for this run, and with score.py of {REF_SHA} for the "
              "references. n/a: no score at this step.", "",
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
