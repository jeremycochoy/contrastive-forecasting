"""The table of one stop of the second stage of cf#513 (timestral_w8192_align_rep1c_cov_d2z80k) against Timestral arm 3
(synthetic8h_moirai_cov_32k of Timestral card 25: the same recipe, window 32,768, scored with a context of 8,192 values).

Our scores: the summary.txt of the B4 scores of the stop in the elisa pull folder of the run (the full context of 8,192
values, and --context 1024). The scores of arm 3: the line "all 97 configs" of its score log at the same step
(score_runs_box/<run>-step<k>000.log of the card). The noise thresholds of the report: 0.0186 GM-MASE, 0.0105 GM-CRPS.
Lower is better.
    python3 stage2_stop_table.py <k>
"""
import re
import sys
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
RUN, SHA = "timestral_w8192_align_rep1c_cov_d2z80k", "fa01ce5e"
ARM3 = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
STOPS = (10, 20, 40, 60, 80)
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")


def ours(k, label):
    p = CF / RUN / "eval" / f"{k}k" / f"{label}_{SHA}" / "gift_eval_results" / "summary.txt"
    if not p.is_file():
        return None
    t = p.read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in NOISE}
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


def arm3(k):
    p = ARM3 / f"synthetic8h_moirai_cov_32k-step{k * 1000}.log"
    if not p.is_file():
        return None
    t = p.read_text()
    m = re.search(r"^all +97 configs: GM-Relative MASE ([0-9.]+), GM-Relative CRPS ([0-9.]+)", t, re.M)
    c = re.search(r"context (\d+) steps", t)
    return {"GM-MASE": float(m.group(1)), "GM-CRPS": float(m.group(2)), "context": int(c.group(1)) if c else None}


def verdict(d, x):
    return "within noise" if abs(d) <= NOISE[x] else ("better" if d < 0 else "worse")


def main():
    k = int(sys.argv[1])
    rows = [f"**{k}k stop** of `{RUN}` (the second stage: L_align with covariates, the shares of Timestral arm 3, D2Z "
            "over 80,000 steps, from the 80k save of the synthetic L_align run). Lower is better.", "",
            "| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |",
            "|---|---|---|---|---|---|"]
    for label, name in (("b4", "full (8,192)"), ("b4_c1024", "1,024")):
        s = ours(k, label)
        if s:
            rows.append(f"| {name} | {s['GM-MASE']:.4f} | {s['GM-CRPS']:.4f} | "
                        + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + " |")
    a, s = arm3(k), ours(k, "b4")
    rows += ["", f"Against Timestral arm 3 (`synthetic8h_moirai_cov_32k`, card 25, context {a['context'] if a else '-'}) at "
             f"{k}k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.", ""]
    if a and s:
        rows += ["| Score | Ours (full context) | Arm 3 | Diff (ours minus arm 3) |", "|---|---|---|---|"]
        for x in NOISE:
            d = round(s[x] - a[x], 4)
            rows.append(f"| {x} | {s[x]:.4f} | {a[x]:.4f} | {d:+.4f} ({verdict(d, x)}) |")
    else:
        rows.append("No score of arm 3 at this step." if s else "No score of ours at this stop yet.")
    curve = []
    for j in STOPS:
        if j > k:
            break
        o, b = ours(j, "b4"), arm3(j)
        curve.append(f"| {j}k | " + (f"{o['GM-MASE']:.4f} / {o['GM-CRPS']:.4f}" if o else "-") + " | "
                     + (f"{b['GM-MASE']:.4f} / {b['GM-CRPS']:.4f}" if b else "-") + " |")
    rows += ["", "Full context curves (GM-MASE / GM-CRPS):", "", "| Stop | Ours | Arm 3 |", "|---|---|---|"] + curve
    print("\n".join(rows))


if __name__ == "__main__":
    main()
