"""The table of the 80k stop of phase 2 of the d192h8 run of cf#513 (timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k:
window 32,768, batch 64, from the _r4_80k save of stage one, D2Z over 80,000 steps). The words of the user (2026-12-15
12:56:44 UTC): "The idea is that a second phase at bigger window will improve signifivatively the performance."

Our scores: the summary.txt of the B4 scores in the elisa pull folder of each run. Phase 2: one head at 80k (256 rows of
32,768, D2Z 15k, code 3c5e53e4), scored with the contexts 32,768 (full), 8,192 and 1,024. Stage one: the 80k head (256
rows of 8,192, D2Z 15k, code 384eda78), scored with the contexts 8,192 (full) and 1,024. The Timestral runs of card 25 at
step 80,000 (the line "all 97 configs" of summary.csv of score_runs_box): moirai_cov8h_d2z (window 8,192, context 8,192)
and moirai_cov8h_d2z_32k (window 32,768, contexts 8,192 and 32,768). The noise thresholds of the report: 0.0186
GM-MASE, 0.0105 GM-CRPS. Lower is better.
    python3 p2_stop_table.py
"""
import csv
import math
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
P2 = "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"
R1 = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")


def ours(run, label, sha, k=80):
    p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt"
    if not p.is_file():
        return None
    t = p.read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in NOISE}
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


def timestral(name):
    p = TS / name / "summary.csv"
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
    p2 = {c: ours(P2, label, "3c5e53e4") for c, label in ((32768, "b4"), (8192, "b4_c8192"), (1024, "b4_c1024"))}
    s1 = {c: ours(R1, label, "384eda78") for c, label in ((8192, "b4"), (1024, "b4_c1024"))}
    t8 = timestral("moirai_cov8h_d2z-step80000")
    t32 = {8192: timestral("moirai_cov8h_d2z_32k-step80000"), 32768: timestral("moirai_cov8h_d2z_32k-step80000-ctx32768")}
    print(f"**80k stop** of `{P2}` (phase 2: window 32,768, batch 64, from the `_r4_80k` save of stage one, D2Z over 80,000 "
          "steps). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.\n")
    print("| Context | Phase 2 at 80k | Stage one at 80k | Timestral 8k at 80k | Timestral 32k at 80k |")
    print("|---|---|---|---|---|")
    for c in (32768, 8192, 1024):
        print(f"| {c:,} | {fmt(p2[c])} | {fmt(s1.get(c))} | {fmt(t8) if c == 8192 else 'n/a'} | {fmt(t32.get(c))} |")
    print("\nPhase 2 minus stage one at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.\n")
    print("| Context | Score | Phase 2 | Stage one | Diff | Verdict |")
    print("|---|---|---|---|---|---|")
    for c in (8192, 1024):
        if p2[c] is None or s1[c] is None:
            continue
        for x in NOISE:
            d = p2[c][x] - s1[c][x]
            print(f"| {c:,} | {x} | {p2[c][x]:.4f} | {s1[c][x]:.4f} | {d:+.4f} | {verdict(d, x)} |")
    print("\nThe terms (GM-MASE / GM-CRPS):\n")
    print("| Run and context | short | medium | long |")
    print("|---|---|---|---|")
    rows = [(f"Phase 2, {c:,}", p2[c]) for c in (32768, 8192, 1024)] + [(f"Stage one, {c:,}", s1[c]) for c in (8192, 1024)]
    rows += [("Timestral 8k, 8,192", t8), ("Timestral 32k, 8,192", t32[8192]), ("Timestral 32k, 32,768", t32[32768])]
    for name, s in rows:
        if s is not None:
            print(f"| {name} | " + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    outliers()


def results(run, label, sha, k=80):
    p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "all_results.csv"
    return {r["dataset"]: r for r in csv.DictReader(p.open())} if p.is_file() else None


def outliers(top=2):
    """The configurations with the largest ratio of CRPS, phase 2 over stage one, at the context of 8,192, and the
    differences of GM-MASE and GM-CRPS over the other configurations (the relative values of score.py: each value over
    that of the seasonal naive of paper/data/gift_eval/seasonal_naive.csv, then the geometric mean)."""
    naive_path = Path(__file__).resolve().parents[4] / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
    naive = {r["dataset"]: r for r in csv.DictReader(naive_path.open())}
    cols = {"GM-MASE": "eval_metrics/MASE[0.5]", "GM-CRPS": "eval_metrics/mean_weighted_sum_quantile_loss"}
    pairs = {8192: (results(P2, "b4_c8192", "3c5e53e4"), results(R1, "b4", "384eda78")),
             1024: (results(P2, "b4_c1024", "3c5e53e4"), results(R1, "b4_c1024", "384eda78"))}
    if any(a is None or b is None for a, b in pairs.values()):
        return
    a, b = pairs[8192]
    names = [n for n in a if n in naive and float(naive[n][cols["GM-MASE"]]) > 0]
    ratio = {n: float(a[n][cols["GM-CRPS"]]) / float(b[n][cols["GM-CRPS"]]) for n in names}
    worst = sorted(names, key=ratio.get, reverse=True)[:top]
    print(f"\nThe {top} configurations with the largest CRPS ratio (phase 2 over stage one) at the context of 8,192:\n")
    print("| Configuration | CRPS, phase 2 | CRPS, stage one | Ratio | MASE, phase 2 | MASE, stage one |")
    print("|---|---|---|---|---|---|")
    for n in worst:
        print(f"| {n} | {float(a[n][cols['GM-CRPS']]):.4g} | {float(b[n][cols['GM-CRPS']]):.4g} | {ratio[n]:.3g} | "
              f"{float(a[n][cols['GM-MASE']]):.4g} | {float(b[n][cols['GM-MASE']]):.4g} |")
    rest = [n for n in names if n not in worst]
    print(f"\nPhase 2 minus stage one over the other {len(rest)} configurations:\n")
    print("| Context | GM-MASE | GM-CRPS |")
    print("|---|---|---|")
    above = []
    for c, (a, b) in pairs.items():
        def gm(r, x):
            return math.exp(sum(math.log(float(r[n][cols[x]]) / float(naive[n][cols[x]])) for n in rest) / len(rest))
        d = {x: gm(a, x) - gm(b, x) for x in cols}
        above += [abs(d[x]) > NOISE[x] for x in cols]
        print(f"| {c:,} | {d['GM-MASE']:+.4f} | {d['GM-CRPS']:+.4f} |")
    print(f"\n{sum(above)} of these {len(above)} differences are above their noise thresholds.")


if __name__ == "__main__":
    main()
