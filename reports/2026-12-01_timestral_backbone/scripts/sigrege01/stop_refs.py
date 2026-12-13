"""The scores of a stop of a run of cf#513 against our best Timestral-5M training and against each window 4,096 run that
has a B4 score at the same stop (run_align_cov_resume_brief.md).

The scores of the runs come from results/<run>/scores.csv (the decode b4 for the full context, b4_c1024 for
--context 1024). The Timestral-5M training comes from results/timestral_refs.csv (the line best, all terms, full
context). The noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.

    python3 stop_refs.py <k> --run <run> [--results results]
"""
import argparse
import csv
from pathlib import Path

NOISE = {"mase": 0.0186, "crps": 0.0105}
EXP = Path(__file__).resolve().parents[2]


def verdict(d, x):
    if abs(d) <= NOISE[x]:
        return "within noise"
    return "better" if d < 0 else "worse"


def scores(path, k):
    """{decode: (GM-MASE, GM-CRPS)} of the rows of a scores.csv at stop k."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["stop_k"]) == k and r["decode"] in ("b4", "b4_c1024"):
                out[r["decode"]] = (float(r["gm_mase"]), float(r["gm_crps"]))
    return out


def cell(new, old, x):
    if new is None or old is None:
        return "-"
    d = new - old
    return f"{d:+.4f} ({verdict(d, x)})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("k", type=int)
    p.add_argument("--run", required=True)
    p.add_argument("--results", default=str(EXP / "results"))
    a = p.parse_args()
    results = Path(a.results)
    new = scores(results / a.run / "scores.csv", a.k)
    if "b4" not in new:
        raise SystemExit(f"no b4 score of {a.run} at {a.k}k in its scores.csv")
    best = {}
    with open(results / "timestral_refs.csv") as f:
        for r in csv.DictReader(f):
            if r["line"] == "best" and r["term"] == "all":
                best[r["metric"]] = float(r["gm"])
    refs = [("our best Timestral-5M training (`timestral_refs.csv`)", {"b4": (best["mase"], best["crps"])})]
    for path in sorted(results.glob("timestral_w4096_*/scores.csv")):
        name = path.parent.name
        if name == a.run:
            continue
        s = scores(path, a.k)
        if "b4" in s:
            refs.append((f"`{name}` at {a.k}k", s))
    print(f"**Against the other runs at {a.k}k** (`{a.run}`: full context {new['b4'][0]:.4f} / {new['b4'][1]:.4f}"
          + (f", 1,024 {new['b4_c1024'][0]:.4f} / {new['b4_c1024'][1]:.4f}" if "b4_c1024" in new else "")
          + "). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.")
    print("")
    print("| Compared run | Full GM-MASE | Diff | Full GM-CRPS | Diff | 1,024 GM-MASE | Diff | 1,024 GM-CRPS | Diff |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, s in refs:
        row = [name]
        for dec in ("b4", "b4_c1024"):
            for i, x in enumerate(("mase", "crps")):
                o = s[dec][i] if dec in s else None
                n = new[dec][i] if dec in new else None
                row += [f"{o:.4f}" if o is not None else "-", cell(n, o, x)]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
