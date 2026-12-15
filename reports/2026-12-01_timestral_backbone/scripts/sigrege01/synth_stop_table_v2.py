"""The stop table of a run on synthetic rows only at window 8,192 (cf#513, run_synth_only_brief.md and
run_contrastive_synth_brief.md).

v2 (2026-12-15): the stop 155k (the end of the contrastive synthetic run, the order of the user), and the score code of
each stop in the curve (the heads of 10k to 75k: 30,000 steps with a cosine schedule, score code 5642826f. The head
of 155k: D2Z 15k, code 04a7ce72 for the head and the scores).

At a stop k, the script prints the B4 scores of the run at the full context (8,192) and with --context 1024, by term.
It compares the full context with the Timestral run synthetic8h_const (their --context 8192), at the same step or at the
2 steps of their scores each 10k around k. It also prints the full-context curve of the run and the divergence test
(from 50k: the GM-MASE more than 0.0186 above the best stop up to k). With --also, it compares each context with
another synthetic run at the same stop. The noise thresholds are those of our runs at window 4,096: 0.0186 GM-MASE and
0.0105 GM-CRPS.

    python3 synth_stop_table_v2.py <k> [--run timestral_w8192_align_rep1c_synth] [--also <other synthetic run>]
        [--cf /home/jupyter/cf_runs/cf-513]
        [--timestral results/timestral_w8192_align_rep1c_synth/timestral_synthetic8h_const_scores.csv]
"""
import argparse
import csv
import re
from pathlib import Path

NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
STOPS = (10, 25, 50, 75, 120, 155, 160, 240, 320)   # 120: the last stop of the synthetic L_align run. 155: the cs run.
LABELS = (("b4", "full (8,192)"), ("b4_c1024", "1,024"))
NAMES = {
    "timestral_w8192_align_rep1c_synth": "L_align, L_rep weight 1 with a constant positive, synthetic rows only, "
                                         "window 8,192",
    "timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth":
        "the contrastive loss 20 / 0.025 / 0.025 (contrastive loss / SIGReg on e / SIGReg on h), tau 2.5, matched "
        "negatives, no representation pair, synthetic rows only, window 8,192",
}
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]


def summary(eval_dir, k, label):
    """({metric: value}, {term: (GM-MASE, GM-CRPS)}, sha8) of the score at stop k with this label, or None."""
    folder = eval_dir / f"{k}k"
    if not folder.is_dir():
        return None
    for d in sorted(folder.iterdir()):
        m = re.fullmatch(rf"{label}_([0-9a-f]{{8}})", d.name)
        path = d / "gift_eval_results" / "summary.txt"
        if not m or not path.is_file():
            continue
        text = path.read_text()
        values = {x: float(re.search(rf"^{x} \(\d+ configs\): ([0-9.]+)", text, re.M).group(1)) for x in NOISE}
        terms = {t: tuple(float(v) for v in re.search(rf"^{t} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)",
                                                     text, re.M).groups()) for t in ("short", "medium", "long")}
        return values, terms, m.group(1)
    return None


def verdict(d, x):
    if abs(d) <= NOISE[x]:
        return "within noise"
    return "better" if d < 0 else "worse"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("k", type=int)
    p.add_argument("--run", default="timestral_w8192_align_rep1c_synth")
    p.add_argument("--cf", default="/home/jupyter/cf_runs/cf-513")
    p.add_argument("--timestral")
    p.add_argument("--also")
    a = p.parse_args()
    eval_dir = Path(a.cf) / a.run / "eval"
    ts_path = (Path(a.timestral) if a.timestral
               else EXP / "results" / "timestral_w8192_align_rep1c_synth" / "timestral_synthetic8h_const_scores.csv")
    ts = {}
    for r in csv.DictReader(open(ts_path)):
        ts.setdefault(int(r["stop_k"]), (float(r["gm_mase"]), float(r["gm_crps"])))
    rows = [f"**{a.k}k stop** of `{a.run}` ({NAMES.get(a.run, a.run)}). Lower is better.", "",
            "| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |",
            "|---|---|---|---|---|---|"]
    full = None
    for label, name in LABELS:
        s = summary(eval_dir, a.k, label)
        if s is None:
            rows.append(f"| {name} | - | - | - | - | - |")
            continue
        values, terms, sha = s
        full = values if label == "b4" else full
        rows.append(f"| {name} | {values['GM-MASE']:.4f} | {values['GM-CRPS']:.4f} | "
                    + " | ".join(f"{terms[t][0]:.4f} / {terms[t][1]:.4f}" for t in ("short", "medium", "long"))
                    + " |")
    if a.also:
        other = Path(a.cf) / a.also / "eval"
        rows += ["", f"Against the synthetic run `{a.also}` ({NAMES.get(a.also, a.also)}) at {a.k}k:", "",
                 "| Context | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |", "|---|---|---|---|---|"]
        for label, name in LABELS:
            mine, theirs = summary(eval_dir, a.k, label), summary(other, a.k, label)
            if mine and theirs:
                cells = []
                for x in NOISE:
                    d = round(mine[0][x] - theirs[0][x], 4)
                    cells += [f"{theirs[0][x]:.4f}", f"{d:+.4f} ({verdict(d, x)})"]
                rows.append(f"| {name} | " + " | ".join(cells) + " |")
            else:
                rows.append(f"| {name} | - | - | - | - |")
    near = [a.k] if a.k in ts else [s for s in (a.k // 10 * 10, a.k // 10 * 10 + 10) if s in ts]
    rows += ["", f"Against the Timestral run `synthetic8h_const` (their `--context 8192`, file `{ts_path.name}`), full "
             "context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
             "| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |", "|---|---|---|---|---|"]
    for s in near:
        m, c = ts[s]
        if full:
            dm, dc = round(full["GM-MASE"] - m, 4), round(full["GM-CRPS"] - c, 4)
            rows.append(f"| {s}k | {m:.4f} | {dm:+.4f} ({verdict(dm, 'GM-MASE')}) | {c:.4f} | {dc:+.4f} "
                        f"({verdict(dc, 'GM-CRPS')}) |")
        else:
            rows.append(f"| {s}k | {m:.4f} | - | {c:.4f} | - |")
    found = {k: s for k in STOPS if k <= a.k and (s := summary(eval_dir, k, "b4"))}
    curve = {k: s[0] for k, s in found.items()}
    rows += ["", "Full context curve of the run (GM-MASE / GM-CRPS, score code): "
             + ", ".join(f"{k}k {v['GM-MASE']:.4f} / {v['GM-CRPS']:.4f} ({found[k][2]})" for k, v in curve.items()) + "."]
    tests = []
    for k in [k for k in curve if k >= 50]:
        best = min((s for s in curve if s <= k), key=lambda s: curve[s]["GM-MASE"])
        d = round(curve[k]["GM-MASE"] - curve[best]["GM-MASE"], 4)
        tests.append(f"{k}k: {d:+.4f} against {best}k, {'diverges' if d > NOISE['GM-MASE'] else 'no divergence'}")
    rows += ["", "Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): "
             + (". ".join(tests) if tests else "no stop at 50k or later yet") + "."]
    print("\n".join(rows))


if __name__ == "__main__":
    main()
