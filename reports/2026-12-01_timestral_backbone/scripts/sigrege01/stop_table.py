"""The tables of one stop of timestral_w4096_tau03_sigrege01 (cf#513) against the reference timestral_w4096_tau03.

The new run: the summary.txt of each B4 score in the elisa pull folder ($CF/<run>/eval/<k>k/<label>_<sha8>/
gift_eval_results/). The reference: the committed summary.txt files of results/run6/eval/<k>k/<label>_<sha8>/ of the
report folder (score code 76227923 at 10k and 25k, 0ea3a758 at 50k and 75k). Label b4: the full context of 4,096
values. Label b4_c1024: --context 1024. Lower is better.

It prints 3 Markdown parts:
  1. The stop: GM-MASE and GM-CRPS of both runs at both contexts, the difference (new minus reference) and its verdict
     against the noise thresholds of the report (0.0186 GM-MASE, 0.0105 GM-CRPS), and the reference files.
  2. The curves: the full context scores of both runs at each stop with a score.
  3. The divergence test of the user: a run diverges when its full context GM-MASE at 50k or later is worse than at its
     best stop (up to that stop) by more than 0.0186.
    python3 stop_table.py <k>
"""
import os
import re
import sys
from pathlib import Path

CF = Path(os.environ.get("CF", "/home/jupyter/cf_runs/cf-513"))
EXP = Path(__file__).resolve().parents[2]
NEW, REF = "timestral_w4096_tau03_sigrege01", "timestral_w4096_tau03"
NEW_EVAL, REF_EVAL = CF / NEW / "eval", EXP / "results" / "run6" / "eval"
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
LABELS = (("b4", "full (4,096)"), ("b4_c1024", "1,024"))
STOPS = (10, 25, 50, 75, 100, 125, 150, 166)


def summary(eval_dir, k, label):
    """({metric: value}, path, sha8) of the score of the stop k with this label, or None."""
    folder = eval_dir / f"{k}k"
    if not folder.is_dir():
        return None
    for d in sorted(folder.iterdir()):
        m = re.fullmatch(rf"{label}_([0-9a-f]{{8}})", d.name)
        if not m:
            continue
        for path in (d / "gift_eval_results" / "summary.txt", d / "summary.txt"):
            if path.is_file():
                text = path.read_text()
                values = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", text, re.M).group(1)) for x in NOISE}
                return values, path, m.group(1)
    return None


def verdict(diff, metric):
    if diff < -NOISE[metric]:
        return "better"
    if diff > NOISE[metric]:
        return "worse"
    return "within noise"


def stop_part(k):
    rows = ["| Context | GM-MASE new | GM-MASE ref | Diff | GM-CRPS new | GM-CRPS ref | Diff |",
            "|---|---|---|---|---|---|---|"]
    files = []
    for label, name in LABELS:
        new, ref = summary(NEW_EVAL, k, label), summary(REF_EVAL, k, label)
        if new is None:
            rows.append(f"| {name} | no score yet |  |  |  |  |  |")
            continue
        cells = [name]
        for x in NOISE:
            d = None if ref is None else new[0][x] - ref[0][x]
            cells += [f"{new[0][x]:.4f}", "-" if ref is None else f"{ref[0][x]:.4f}",
                      "-" if d is None else f"{d:+.4f} ({verdict(d, x)})"]
        rows.append("| " + " | ".join(cells) + " |")
        if ref is not None:
            files.append(f"`{ref[1].relative_to(EXP)}` (score code {ref[2]})")
    rows.append("")
    rows.append("Reference files: " + (", ".join(files) if files else "none at this stop") + ".")
    return rows


def curve(eval_dir):
    """{k: (gm_mase, gm_crps)} of the full context scores."""
    out = {}
    for k in STOPS:
        s = summary(eval_dir, k, "b4")
        if s:
            out[k] = (s[0]["GM-MASE"], s[0]["GM-CRPS"])
    return out


def test(c):
    """{k: (best stop up to k, difference to it, verdict)} for each stop k >= 50 of the curve c."""
    out = {}
    for k in sorted(c):
        if k < 50:
            continue
        best = min((s for s in c if s <= k), key=lambda s: c[s][0])
        d = c[k][0] - c[best][0]
        out[k] = (best, d, "diverges" if d > NOISE["GM-MASE"] else "no divergence")
    return out


def main(k):
    rows = [f"**{k}k stop**", ""] + stop_part(k)
    new, ref = curve(NEW_EVAL), curve(REF_EVAL)
    rows += ["", "Full context curves (GM-MASE / GM-CRPS):", "",
             "| Run | " + " | ".join(f"{s}k" for s in STOPS if s in new or s in ref) + " |",
             "|---|" + "---|" * len([s for s in STOPS if s in new or s in ref])]
    for name, c in (("new", new), ("reference", ref)):
        cells = [f"{c[s][0]:.4f} / {c[s][1]:.4f}" if s in c else "-" for s in STOPS if s in new or s in ref]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    rows += ["", "Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):"]
    for name, c in (("new", new), ("reference", ref)):
        t = test(c)
        best = min(c, key=lambda s: c[s][0]) if c else None
        text = "; ".join(f"{s}k: {d:+.4f} against {b}k, {v}" for s, (b, d, v) in t.items())
        rows.append(f"- {name}: best stop so far {best}k ({c[best][0]:.4f}); "
                    + (text if text else "no stop at 50k or later yet") + ".")
    print("\n".join(rows))


if __name__ == "__main__":
    main(int(sys.argv[1]))
