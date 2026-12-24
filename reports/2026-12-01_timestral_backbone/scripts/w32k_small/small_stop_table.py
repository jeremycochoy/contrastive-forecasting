"""The table of one stop of a small run of the recipe of run C on elisa (cf#513, run_small_elisa_brief.md, rep1c_stop_table.py
of w32k_c_rep1c for these runs). S64: `timestral_w32768_d64h4_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` (width
64, 4 heads of 16, 3 + 3 layers, 369,536 parameters). S128: `timestral_w32768_d128h8_l3_align_cov_rep0_p16_scratch_emaramp_b64_
fb64_d2z80k` (width 128, 8 heads of 16, 3 + 3 layers, 1,450,240 parameters). Both: the flags of run C with these sizes, and
the Hub stream (no --data-root). Code e2c14843 for the training, the heads and the scores.
The references at the same step (the brief, "Records and messages"), at the contexts 32,768, 8,192 and 1,024: run C
(`timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k`, 11,531,264 parameters, scores of e2c14843) and
the other small run when it has the stop. All: the Timestral decode (score.py of e2c14843), one head a stop (256 rows of
32,768 values, D2Z 15k). Noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 small_stop_table.py <S64|S128> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
SHA = "e2c14843"
RUNS = {"S64": ("timestral_w32768_d64h4_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", 64, 4, "369,536"),
        "S128": ("timestral_w32768_d128h8_l3_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k", 128, 8, "1,450,240")}
RUN_C = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {32768: "ts", 8192: "ts_c8192", 1024: "ts_c1024"}   # the Timestral decode of score.py e2c14843
STOPS = (10, 20, 40, 60, 80)


def ours(folder, label, k):
    p = folder / "eval" / f"{k}k" / f"{label}_{SHA}" / "gift_eval_results" / "summary.txt"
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
    p.add_argument("tag", choices=sorted(RUNS))
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    k, (run, width, heads, params) = a.k, RUNS[a.tag]
    other = "S128" if a.tag == "S64" else "S64"
    folder, ofolder = CF / "elisa_train" / run, CF / "elisa_train" / RUNS[other][0]
    me = {c: ours(folder, LABELS[c], k) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all {len(LABELS)} scores are on elisa")
    refs = [(f"run C at {k}k", {c: ours(CF / RUN_C, LABELS[c], k) for c in LABELS})]
    oth = {c: ours(ofolder, LABELS[c], k) for c in LABELS}
    if all(v is not None for v in oth.values()):
        refs.append((f"{other} at {k}k", oth))
    redraws = subprocess.run([sys.executable, str(CF / "w32k_small" / "redraws.py"), str(folder / "logs" / "train.log")],
                             capture_output=True, text=True).stdout.strip()
    lines = [f"**{k}k stop** of {a.tag} `{run}` (window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, width "
             f"{width} ({heads} heads of 16), {params} parameters, forecast blocks of 1 to 64 patches (1,024 values), from "
             "scratch, the EMA ramp, L_rep weight 0; the flags of run C `" + RUN_C + f"` with `--width {width} --heads {heads} "
             "--encoder-layers 3 --forecaster-layers 3`, the Hub stream on elisa GPU 0). 97 configs, GM-MASE / GM-CRPS. Lower "
             "is better.", "", redraws, "",
             f"The decode: the Timestral decode (score.py of {SHA}) for each run. Run C: 11,531,264 parameters.", "",
             f"| Context | {a.tag} at {k}k | " + " | ".join(n for n, _ in refs) + " |",
             "|---|---|" + "---|" * len(refs)]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | " + " | ".join(fmt(r[c]) for _, r in refs) + " |")
    lines += ["", f"{a.tag} minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in LABELS:
        for name, r in refs:
            if r[c] is None:
                continue
            for x in NOISE:
                d = me[c][x] - r[c][x]
                lines.append(f"| {c:,} | {name} | {x} | {me[c][x]:.4f} | {r[c][x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    rows = [(f"{a.tag} at {k}k, {c:,}", me[c]) for c in LABELS] + [(f"{name}, {c:,}", r[c]) for name, r in refs for c in LABELS]
    for name, s in rows:
        if s is not None:
            lines.append(f"| {name} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    more = [(j, ours(folder, LABELS[32768], j)) for j in STOPS if j != k]
    more = [(j, s) for j, s in more if s is not None]
    if more:
        lines += ["", f"The full-context GM-MASE / GM-CRPS of the other scored stops of {a.tag}: " +
                  ", ".join(f"{j}k {s['GM-MASE']:.4f} / {s['GM-CRPS']:.4f}" for j, s in more) + "."]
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
