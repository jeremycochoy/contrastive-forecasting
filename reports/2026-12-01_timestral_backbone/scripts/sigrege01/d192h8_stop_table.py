"""The table of one stop of the d192h8 run of cf#513 (timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k) against the
Timestral run moirai_cov8h_d2z of card 25 ("the timestral 8k" of the user: from scratch, window 8,192, D2Z over 80,000
steps, scored with a context of 8,192 values). It is stage2_stop_table.py with this run and this reference.

Our scores: the summary.txt of the B4 scores of the stop in the elisa pull folder of the run (the full context of 8,192
values, and --context 1024). The heads: D2Z 15k (train_head.py --schedule linear --steps 15000). The code of the head
and the scores of each stop is in the tables: 04a7ce72 for 10k, 384eda78 from 20k on (the order of the orchestrator of
2026-12-15, after gate 2). The scores of moirai_cov8h_d2z: the line "all 97 configs" of its score log at the same step
(score_runs_box/moirai_cov8h_d2z-step<k>000.log of the card). The noise thresholds of the report: 0.0186 GM-MASE,
0.0105 GM-CRPS. Lower is better. With --vs, a second table and a curve column against another run of ours at the same
stop (the second stage with no L_rep: timestral_w8192_align_cov_rep0_d2z80k).
    python3 d192h8_stop_table.py <k> [--run <run>] [--vs <run>]
"""
import argparse
import re
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
RUN = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
# The score codes of the stops, newest first: 384eda78 (from 20k on) and 04a7ce72 (10k, and the runs of the second
# stage). A stop takes the first code with a summary.txt. The tables give the code of each stop.
SHAS = ("384eda78", "04a7ce72", "fa01ce5e")
TS = Path("/home/jupyter/rnd_runs/timestral-reproduction-25/score_runs_box")
STOPS = (10, 20, 40, 60, 80)
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
TERMS = ("short", "medium", "long")


DESCRIPTION = {
    "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k": "L_align with covariates and no L_rep, from scratch, width 192, "
                                                             "8 heads of size 24, the shares of moirai_cov8h_d2z, D2Z over "
                                                             "80,000 steps",
    "timestral_w8192_align_rep1c_cov_d2z80k": "the second stage: L_align with covariates, the shares of Timestral arm 3, "
                                              "D2Z over 80,000 steps, from the 80k save of the synthetic L_align run",
    "timestral_w8192_align_cov_rep0_d2z80k": "the second stage with no L_rep (--rep-weight 0), all other flags and the "
                                             "start as timestral_w8192_align_rep1c_cov_d2z80k",
}


def ours(k, label, run=RUN):
    for sha in SHAS:
        p = CF / run / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt"
        if p.is_file():
            break
    else:
        return None
    t = p.read_text()
    out = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", t, re.M).group(1)) for x in NOISE}
    out["code"] = sha
    for term in TERMS:
        m = re.search(rf"^{term} \(\d+ configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)", t, re.M)
        out[term] = (float(m.group(1)), float(m.group(2)))
    return out


def arm3(k):
    p = TS / f"moirai_cov8h_d2z-step{k * 1000}.log"
    if not p.is_file():
        return None
    t = p.read_text()
    m = re.search(r"^all +97 configs: GM-Relative MASE ([0-9.]+), GM-Relative CRPS ([0-9.]+)", t, re.M)
    c = re.search(r"context (\d+) steps", t)
    return {"GM-MASE": float(m.group(1)), "GM-CRPS": float(m.group(2)), "context": int(c.group(1)) if c else None}


def verdict(d, x):
    return "within noise" if abs(d) <= NOISE[x] else ("better" if d < 0 else "worse")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("k", type=int)
    p.add_argument("--run", default=RUN)
    p.add_argument("--vs")
    args = p.parse_args()
    k, run, vs = args.k, args.run, args.vs
    rows = [f"**{k}k stop** of `{run}` ({DESCRIPTION[run]}). Lower is better.", "",
            "| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS | Head and score code |",
            "|---|---|---|---|---|---|---|"]
    for label, name in (("b4", "full (8,192)"), ("b4_c1024", "1,024")):
        s = ours(k, label, run)
        if s:
            rows.append(f"| {name} | {s['GM-MASE']:.4f} | {s['GM-CRPS']:.4f} | "
                        + " | ".join(f"{s[t][0]:.4f} / {s[t][1]:.4f}" for t in TERMS) + f" | {s['code']} |")
    a, s = arm3(k), ours(k, "b4", run)
    rows += ["", f"Against the Timestral run `moirai_cov8h_d2z` (card 25, context {a['context'] if a else '-'}) at "
             f"{k}k. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.", ""]
    if a and s:
        rows += ["| Score | Ours (full context) | Timestral 8k | Diff (ours minus theirs) |", "|---|---|---|---|"]
        for x in NOISE:
            d = round(s[x] - a[x], 4)
            rows.append(f"| {x} | {s[x]:.4f} | {a[x]:.4f} | {d:+.4f} ({verdict(d, x)}) |")
    else:
        rows.append("No score of moirai_cov8h_d2z at this step." if s else "No score of ours at this stop yet.")
    if vs:
        rows += ["", f"Against `{vs}` at the same stop ({k}k), with the same 2 contexts.", "",
                 "| Context | Score | This run | That run | Diff (this minus that) |", "|---|---|---|---|---|"]
        for label, name in (("b4", "full (8,192)"), ("b4_c1024", "1,024")):
            o, v = ours(k, label, run), ours(k, label, vs)
            for x in NOISE:
                if o and v:
                    d = round(o[x] - v[x], 4)
                    rows.append(f"| {name} | {x} | {o[x]:.4f} | {v[x]:.4f} | {d:+.4f} ({verdict(d, x)}) |")
                else:
                    rows.append(f"| {name} | {x} | " + (f"{o[x]:.4f}" if o else "-") + " | "
                                + (f"{v[x]:.4f}" if v else "- (no score yet)") + " | - |")
    fmt = lambda o: f"{o['GM-MASE']:.4f} / {o['GM-CRPS']:.4f} ({o['code']})" if o and "code" in o else (
        f"{o['GM-MASE']:.4f} / {o['GM-CRPS']:.4f}" if o else "-")
    curve = []
    for j in STOPS:
        if j > k:
            break
        curve.append(f"| {j}k | {fmt(ours(j, 'b4', run))} | " + (f"{fmt(ours(j, 'b4', vs))} | " if vs else "")
                     + f"{fmt(arm3(j))} |")
    head = "| Stop | Ours | " + ("That run | " if vs else "") + "Timestral 8k |"
    rows += ["", "Full context curves (GM-MASE / GM-CRPS, with the code of our heads and scores):", "", head, "|---|---|" + ("---|" if vs else "") + "---|"] + curve
    print("\n".join(rows))


if __name__ == "__main__":
    main()
