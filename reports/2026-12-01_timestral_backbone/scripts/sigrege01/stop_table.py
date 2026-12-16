"""The tables of one stop of a contrastive loss run of cf#513 at window 4,096 against the reference timestral_w4096_tau03
and, with --also, against other runs.

The runs: the summary.txt of each B4 score in the elisa pull folder of the run ($CF/<run>/eval/<k>k/<label>_<sha8>/
gift_eval_results/. The collect step copies it to results/<run>/eval/<k>k/<label>_<sha8>/ of the report folder). The
reference: the committed summary.txt files of results/run6/eval/<k>k/<label>_<sha8>/ (score code 76227923 at 10k and
25k, 0ea3a758 at 50k and 75k). Label b4: the full context of 4,096 values. Label b4_c1024: --context 1024. Lower is
better.

It prints 3 Markdown parts:
  1. The stop: GM-MASE and GM-CRPS of the run and of each compared run at both contexts, the difference (the run minus
     the compared run) and its verdict against the noise thresholds of the report (0.0186 GM-MASE, 0.0105 GM-CRPS),
     and the files of the compared scores.
  2. The curves: the full context scores of each run at each stop with a score.
  3. The divergence test (a rule of the orchestrator): a run diverges when its full context GM-MASE at 50k or later
     is worse than at its best stop (up to that stop) by more than 0.0186.
With --same-path <run>: that run has the same seed and data, and the same loss up to a scale (AdamW does not see the
scale). Its scores give a check of the same path at a stop (the difference, with no noise verdict), never a second
sample and never a mean. Its curve is shown, with no divergence test.
    python3 stop_table.py <k> [--run timestral_w4096_tau03_sigrege01] [--also <run> ...] [--same-path <run>]
"""
import argparse
import os
import re
from pathlib import Path

CF = Path(os.environ.get("CF", "/home/jupyter/cf_runs/cf-513"))
EXP = Path(__file__).resolve().parents[2]
REF = "timestral_w4096_tau03"
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
LABELS = (("b4", "full (4,096)"), ("b4_c1024", "1,024"))
STOPS = (10, 25, 50, 75, 100, 125, 150, 166)
NAMES = {  # the content of each run: the weights of the contrastive loss, of SIGReg on e and of SIGReg on h, and tau
    "timestral_w4096_tau03": "4 / 1 / 1, tau 0.3 (reference)",
    "timestral_w4096_tau03_sigrege01": "4 / 0.1 / 1, tau 0.3 (stopped at 28,600 steps)",
    "timestral_w4096_tau03_cw1": "1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps)",
    "timestral_w4096_tau25_cw1": "1 / 0.025 / 0.25, tau 2.5 (stopped at 100,200 steps)",
    "timestral_w4096_tau03_cw1_dk07": "1 / 0.025 / 0.25, tau 0.3, DropKey 0.7 (stopped at 50,200 steps)",
    "timestral_w4096_tau25_cw20": "20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps)",
    "timestral_w4096_tau25_cw20_ema_const": "20 / 0.025 / 0.25, tau 2.5, constant EMA (stopped at 53,508 steps)",
    "timestral_w4096_tau25_cw20_ema0": "20 / 0.025 / 0.25, tau 2.5, no teacher (stopped at 43,111 steps)",
    "timestral_w4096_tau25_cw100": "100 / 0.025 / 0.25, tau 2.5 (stopped at 145,140 steps)",
    "timestral_w4096_tau25_cw20_matched": "20 / 0.025 / 0.25, tau 2.5, matched negatives",
    "timestral_w4096_tau25_cw20_matched_norep": "20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair",
    "timestral_w4096_tau25_cw20_matched_norep_dk025": "20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25",
    "timestral_w4096_tau25_cw20_norep_dk025": "20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25",
    "timestral_w4096_align": "L_align (baseline)",
    "timestral_w4096_align_cov_rep1c": "L_align with covariates, L_rep weight 1 with a constant positive",
    "timestral_w4096_align_cov_rep1c_fqinf": "L_align with covariates, L_rep weight 1 with a constant positive, the failed start (stopped at 10,000 steps)",
}


# The runs whose scores are committed in a results folder of another name: read from there (the reference and the
# baseline of the L_align runs, results/run5).
COMMITTED = {REF: "run6", "timestral_w4096_align": "run5"}


def eval_dir(run):
    return EXP / "results" / COMMITTED[run] / "eval" if run in COMMITTED else CF / run / "eval"


def summary(run, k, label):
    """({metric: value}, path in the report folder, sha8) of the score of run at stop k with this label, or None."""
    folder = eval_dir(run) / f"{k}k"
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
                shown = (path.relative_to(EXP) if run in COMMITTED
                         else Path("results") / run / "eval" / f"{k}k" / d.name / "summary.txt")
                return values, shown, m.group(1)
    return None


def verdict(diff, metric):
    if diff < -NOISE[metric]:
        return "better"
    if diff > NOISE[metric]:
        return "worse"
    return "within noise"


def stop_part(k, run, others):
    rows = ["| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |",
            "|---|---|---|---|---|---|---|---|"]
    files = []
    for label, cname in LABELS:
        new = summary(run, k, label)
        for other in others:
            ref = summary(other, k, label)
            if new is None:
                rows.append(f"| {cname} | {NAMES.get(other, other)} | no score yet |  |  |  |  |  |")
                continue
            cells = [cname, NAMES.get(other, other)]
            for x in NOISE:
                d = None if ref is None else round(new[0][x] - ref[0][x], 4)   # equal to the threshold: within noise
                cells += [f"{new[0][x]:.4f}", "-" if ref is None else f"{ref[0][x]:.4f}",
                          "-" if d is None else f"{d:+.4f} ({verdict(d, x)})"]
            rows.append("| " + " | ".join(cells) + " |")
            if ref is not None:
                files.append(f"`{ref[1]}` (score code {ref[2]})")
    rows += ["", "Compared files: " + (", ".join(files) if files else "none at this stop") + "."]
    return rows


def curve(run):
    """{k: (gm_mase, gm_crps)} of the full context scores."""
    out = {}
    for k in STOPS:
        s = summary(run, k, "b4")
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
        d = round(c[k][0] - c[best][0], 4)
        out[k] = (best, d, "diverges" if d > NOISE["GM-MASE"] else "no divergence")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("k", type=int)
    p.add_argument("--run", default="timestral_w4096_tau03_sigrege01")
    p.add_argument("--also", nargs="*", default=[])
    p.add_argument("--same-path")
    a = p.parse_args()
    runs = [a.run, REF] + a.also
    rows = [f"**{a.k}k stop** of `{a.run}` ({NAMES.get(a.run, a.run)}). Each run is named by its weights (contrastive "
            "loss / SIGReg on e / SIGReg on h) and its tau.", ""] + stop_part(a.k, a.run, [REF] + a.also)
    if a.same_path:
        checks = []
        for label, cname in LABELS:
            new, old = summary(a.run, a.k, label), summary(a.same_path, a.k, label)
            if new and old:
                checks.append(f"- {cname}: GM-MASE {new[0]['GM-MASE'] - old[0]['GM-MASE']:+.4f}, "
                              f"GM-CRPS {new[0]['GM-CRPS'] - old[0]['GM-CRPS']:+.4f}")
        rows += ["", f"Same path check, not a second sample: `{a.run}` has the same seed and data as `{a.same_path}`, "
                 "and the same loss up to a scale. Difference at this stop (this run minus "
                 f"`{a.same_path}`):"] + (checks if checks else [
                     f"- no score of `{a.same_path}` at this stop." if summary(a.run, a.k, "b4")
                     else "- no score of this run at this stop yet."])
    curves = {r: curve(r) for r in runs + ([a.same_path] if a.same_path else [])}
    shown = [s for s in STOPS if any(s in c for c in curves.values())]
    rows += ["", "Full context curves (GM-MASE / GM-CRPS):", "",
             "| Run | " + " | ".join(f"{s}k" for s in shown) + " |", "|---|" + "---|" * len(shown)]
    for r in runs + ([a.same_path] if a.same_path else []):
        cells = [f"{curves[r][s][0]:.4f} / {curves[r][s][1]:.4f}" if s in curves[r] else "-" for s in shown]
        rows.append(f"| {NAMES.get(r, r)} | " + " | ".join(cells) + " |")
    rows += ["", "Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):"]
    for r in runs:
        c = curves[r]
        if not c:
            rows.append(f"- {NAMES.get(r, r)}: no score yet.")
            continue
        best = min(c, key=lambda s: c[s][0])
        text = "; ".join(f"{s}k: {d:+.4f} against {b}k, {v}" for s, (b, d, v) in test(c).items())
        rows.append(f"- {NAMES.get(r, r)}: best stop so far {best}k ({c[best][0]:.4f}); "
                    + (text if text else "no stop at 50k or later yet") + ".")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
