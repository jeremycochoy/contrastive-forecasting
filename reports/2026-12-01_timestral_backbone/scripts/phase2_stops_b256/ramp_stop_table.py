"""The table of one stop of the 2 runs with the EMA ramp (cf#513, 2026-12-16, the order of the user of about 11:35 UTC):
timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k (rep0) and timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k
(rep1c: --rep-weight 1 --rep-positive constant). Both: the flags of the width-192 run with --ema-schedule ramp (the
teacher momentum ramps from 0.99995 to 1 at step 80,000). The references at the same step: the width-192 run
(timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k, the EMA momentum fixed at 0.99995, its heads: code 04a7ce72 at
10k, 384eda78 after) and the Timestral run moirai_cov8h_d2z (the line "all 97 configs" of summary.csv of score_runs_box,
context 8,192). Our scores: the summary.txt of the B4 scores in the elisa folder of each run (one head a stop: 256 rows of
8,192, D2Z 15k, code 3c5e53e4, the contexts 8,192 (full) and 1,024). Noise thresholds of the report: 0.0186 GM-MASE,
0.0105 GM-CRPS. Lower is better.
    python3 ramp_stop_table.py <rep0|rep1c> <k> [--md <stop_<k>k.md>] [--csv <scores.csv>]
"""
import argparse
import csv
import math
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
RUNS = {"rep0": "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
        "rep1c": "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"}
FIXED = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")
LABELS = {8192: "b4", 1024: "b4_c1024"}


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


def timestral(k):
    p = TS / f"moirai_cov8h_d2z-step{k * 1000}" / "summary.csv"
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


def results(run, label, sha, k):
    p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "all_results.csv"
    return {r["dataset"]: r for r in csv.DictReader(p.open())} if p.is_file() else None


def outliers(run, k, sha, top=1):
    """The configuration with the largest CRPS ratio, the EMA-ramp run over the width-192 run with the EMA fixed, at the
    context 8,192, and the 2 geometric means of each run over the other configurations (the relative values of score.py:
    each value over that of the seasonal naive of paper/data/gift_eval/seasonal_naive.csv)."""
    naive_path = Path(__file__).resolve().parents[4] / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
    if not naive_path.is_file():
        naive_path = Path("/home/jupyter/cf_runs/cf-513/runner/wt_sigrege01/paper/data/gift_eval/seasonal_naive.csv")
    naive = {r["dataset"]: r for r in csv.DictReader(naive_path.open())}
    cols = {"GM-MASE": "eval_metrics/MASE[0.5]", "GM-CRPS": "eval_metrics/mean_weighted_sum_quantile_loss"}
    a, b = results(run, "b4", "3c5e53e4", k), results(FIXED, "b4", sha, k)
    if a is None or b is None:
        return []
    names = [n for n in a if n in naive and n in b and float(naive[n][cols["GM-MASE"]]) > 0]
    ratio = {n: float(a[n][cols["GM-CRPS"]]) / float(b[n][cols["GM-CRPS"]]) for n in names}
    worst = sorted(names, key=ratio.get, reverse=True)[:top]
    rest = [n for n in names if n not in worst]

    def gm(r, x):
        return math.exp(sum(math.log(float(r[n][cols[x]]) / float(naive[n][cols[x]])) for n in rest) / len(rest))

    out = ["", "The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:", "",
           "| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |", "|---|---|---|---|---|---|"]
    for n in worst:
        out.append(f"| {n} | {float(a[n][cols['GM-CRPS']]):.4g} | {float(b[n][cols['GM-CRPS']]):.4g} | {ratio[n]:.3g} | "
                   f"{float(a[n][cols['GM-MASE']]):.4g} | {float(b[n][cols['GM-MASE']]):.4g} |")
    out += ["", f"Over the other {len(rest)} configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp "
            f"{gm(a, 'GM-MASE'):.4f} / {gm(a, 'GM-CRPS'):.4f}, EMA fixed {gm(b, 'GM-MASE'):.4f} / {gm(b, 'GM-CRPS'):.4f}, "
            f"difference {gm(a, 'GM-MASE') - gm(b, 'GM-MASE'):+.4f} / {gm(a, 'GM-CRPS') - gm(b, 'GM-CRPS'):+.4f}."]
    car = "car_parts/M/short"
    if car in names:
        rest = [n for n in names if n != car]
        out += ["", f"{car} at the context 8,192: CRPS {float(a[car][cols['GM-CRPS']]):.4g} (EMA ramp), "
                f"{float(b[car][cols['GM-CRPS']]):.4g} (EMA fixed). Without it, over {len(rest)} configurations: EMA ramp "
                f"{gm(a, 'GM-MASE'):.4f} / {gm(a, 'GM-CRPS'):.4f}, EMA fixed {gm(b, 'GM-MASE'):.4f} / {gm(b, 'GM-CRPS'):.4f}, "
                f"difference {gm(a, 'GM-MASE') - gm(b, 'GM-MASE'):+.4f} / {gm(a, 'GM-CRPS') - gm(b, 'GM-CRPS'):+.4f}."]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", choices=tuple(RUNS))
    p.add_argument("k", type=int)
    p.add_argument("--md")
    p.add_argument("--csv")
    a = p.parse_args()
    run, k = RUNS[a.run], a.k
    me = {c: ours(run, LABELS[c], "3c5e53e4", k) for c in LABELS}
    if any(v is None for v in me.values()):
        raise SystemExit(f"{run} {k}k: not all 2 scores are on elisa")
    sha = "04a7ce72" if k == 10 else "384eda78"
    fixed = {c: ours(FIXED, LABELS[c], sha, k) for c in LABELS}
    ts = {8192: timestral(k), 1024: None}
    what = ("L_rep weight 0" if a.run == "rep0" else "L_rep weight 1 with a constant positive")
    lines = [f"**{k}k stop** of `{run}` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum "
             f"ramps from 0.99995 to 1 at step 80,000, {what}). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.", "",
             f"| Context | EMA ramp at {k}k | Width-192 run, EMA fixed, at {k}k | Timestral 8k at {k}k |", "|---|---|---|---|"]
    for c in LABELS:
        lines.append(f"| {c:,} | {fmt(me[c])} | {fmt(fixed[c])} | {fmt(ts[c])} |")
    lines += ["", "The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
              "| Context | Reference | Score | Ours | Reference value | Diff | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in LABELS:
        for name, r in ((f"Width-192 run, EMA fixed, at {k}k", fixed[c]), (f"Timestral 8k at {k}k", ts[c])):
            if r is None:
                continue
            for x in NOISE:
                d = me[c][x] - r[x]
                lines.append(f"| {c:,} | {name} | {x} | {me[c][x]:.4f} | {r[x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    lines += ["", "The terms (GM-MASE / GM-CRPS):", "", "| Run and context | short | medium | long |", "|---|---|---|---|"]
    for name, s in [(f"EMA ramp at {k}k, {c:,}", me[c]) for c in LABELS] + \
                   [(f"Width-192 run, EMA fixed, at {k}k, {c:,}", fixed[c]) for c in LABELS] + [(f"Timestral 8k at {k}k, 8,192", ts[8192])]:
        if s is not None:
            lines.append(f"| {name} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    lines += outliers(run, k, sha)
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
        new = [{"run": run, "stop_k": k, "decode": LABELS[c], "score_sha": "3c5e53e4", "gm_mase": me[c]["GM-MASE"],
                "gm_crps": me[c]["GM-CRPS"], "configs": 97,
                **{f"{t}_gm_{x}": me[c][t][i] for t in TERMS for i, x in enumerate(("mase", "crps"))}} for c in LABELS]
        rows = sorted(keep + new, key=lambda r: (r["run"], int(r["stop_k"]), list(LABELS.values()).index(r["decode"])))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
