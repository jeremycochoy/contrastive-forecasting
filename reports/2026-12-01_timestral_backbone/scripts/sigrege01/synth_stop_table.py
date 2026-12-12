"""The stop table of the run on synthetic rows only at window 8,192 (cf#513, run_synth_only_brief.md).

At a stop k, the script prints the B4 scores of the run at the full context (8,192) and with --context 1024, by term.
It compares the full context with the Timestral run synthetic8h_const (their --context 8192), at the same step or at the
2 steps of their scores each 10k around k. It also prints the full-context curve of the run and the divergence test
(from 50k: the GM-MASE more than 0.0186 above the best stop up to k). The noise thresholds are those of our runs at
window 4,096: 0.0186 GM-MASE and 0.0105 GM-CRPS.

    python3 synth_stop_table.py <k> [--run timestral_w8192_align_rep1c_synth] [--cf /home/jupyter/cf_runs/cf-513]
        [--timestral results/timestral_w8192_align_rep1c_synth/timestral_synthetic8h_const_scores.csv]
"""
import argparse
import csv
import re
from pathlib import Path

NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
STOPS = (10, 25, 50, 75, 160, 240, 320)
LABELS = (("b4", "full (8,192)"), ("b4_c1024", "1,024"))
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
    a = p.parse_args()
    eval_dir = Path(a.cf) / a.run / "eval"
    ts_path = Path(a.timestral) if a.timestral else EXP / "results" / a.run / "timestral_synthetic8h_const_scores.csv"
    ts = {}
    for r in csv.DictReader(open(ts_path)):
        ts.setdefault(int(r["stop_k"]), (float(r["gm_mase"]), float(r["gm_crps"])))
    rows = [f"**{a.k}k stop** of `{a.run}` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, "
            "window 8,192). Lower is better.", "",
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
    near = [a.k] if a.k in ts else [s for s in (a.k // 10 * 10, a.k // 10 * 10 + 10) if s in ts]
    rows += ["", f"Against the Timestral run `synthetic8h_const` (their `--context 8192`; `{ts_path.name}`), full "
             "context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.", "",
             "| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |", "|---|---|---|---|---|"]
    for s in near:
        m, c = ts[s]
        if full:
            dm, dc = full["GM-MASE"] - m, full["GM-CRPS"] - c
            rows.append(f"| {s}k | {m:.4f} | {dm:+.4f} ({verdict(dm, 'GM-MASE')}) | {c:.4f} | {dc:+.4f} "
                        f"({verdict(dc, 'GM-CRPS')}) |")
        else:
            rows.append(f"| {s}k | {m:.4f} | - | {c:.4f} | - |")
    curve = {k: s[0] for k in STOPS if k <= a.k and (s := summary(eval_dir, k, "b4"))}
    rows += ["", "Full context curve of the run (GM-MASE / GM-CRPS): "
             + ", ".join(f"{k}k {v['GM-MASE']:.4f} / {v['GM-CRPS']:.4f}" for k, v in curve.items()) + "."]
    tests = []
    for k in [k for k in curve if k >= 50]:
        best = min((s for s in curve if s <= k), key=lambda s: curve[s]["GM-MASE"])
        d = curve[k]["GM-MASE"] - curve[best]["GM-MASE"]
        tests.append(f"{k}k: {d:+.4f} against {best}k, {'diverges' if d > NOISE['GM-MASE'] else 'no divergence'}")
    rows += ["", "Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): "
             + ("; ".join(tests) if tests else "no stop at 50k or later yet") + "."]
    print("\n".join(rows))


if __name__ == "__main__":
    main()
