"""The scores of a run of cf#513 at each stop against the references of the #486 resblock head.

It reads the summary.txt of each score of the run (<run dir>/eval/<k>k/<decode>_<sha8>/gift_eval_results/)
and reports/2026-11-28_reconstruction_head/results/step4_scores.csv (dark green seed 1 and seed 2, tau
0.3, "No DropKey", "No time-scale embedding"). It prints one table for each stop, with the gap of the
run to the mean of the 2 dark green seeds and the noise of the verdict rule (0.0186 GM-MASE, 0.0105
GM-CRPS), and writes the rows of the run to <out csv>.
    python3 score_table.py <run dir> <step4_scores.csv> <out csv>
"""
import csv
import re
import sys
from pathlib import Path

NOISE = {"gm_mase": 0.0186, "gm_crps": 0.0105}
REFS = ["Reference, seed 1", "Reference, seed 2", "Joint loss, tau 0.3 (6+6, width 320)", "No DropKey",
        "No time-scale embedding"]
SHORT = {"Reference, seed 1": "dark green seed 1", "Reference, seed 2": "dark green seed 2",
         "Joint loss, tau 0.3 (6+6, width 320)": "tau 0.3", "No DropKey": "No DropKey",
         "No time-scale embedding": "No time-scale embedding"}


def run_scores(run_dir):
    """[(k, decode, sha8, gm_mase, gm_crps, configs, {term: (mase, crps, n)})] of each summary.txt."""
    out = []
    for p in sorted(Path(run_dir, "eval").glob("*k/*_*/gift_eval_results/summary.txt")):
        k = int(p.parts[-4][:-1])
        decode, sha = p.parts[-3].rsplit("_", 1)
        text = p.read_text()
        gm = {m.group(1): (float(m.group(3)), int(m.group(2)))
              for m in re.finditer(r"^GM-(MASE|CRPS) \((\d+) configs\): ([0-9.]+)", text, re.M)}
        terms = {m.group(1): (float(m.group(3)), float(m.group(4)), int(m.group(2)))
                 for m in re.finditer(r"^(short|medium|long) \((\d+) configs\): GM-MASE ([0-9.]+), GM-CRPS ([0-9.]+)",
                                      text, re.M)}
        if "MASE" in gm and "CRPS" in gm:
            out.append((k, decode, sha, gm["MASE"][0], gm["CRPS"][0], gm["MASE"][1], terms))
    return sorted(out, key=lambda r: (r[0], r[1], r[2]))


def main():
    run_dir, ref_csv, out_csv = sys.argv[1:4]
    refs = {}
    with open(ref_csv) as f:
        for row in csv.DictReader(f):
            refs[(row["series"], int(row["stop_k"]))] = (float(row["gm_mase"]), float(row["gm_crps"]))
    rows = run_scores(run_dir)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "stop_k", "decode", "score_sha", "gm_mase", "gm_crps", "configs",
                    "short_gm_mase", "short_gm_crps", "medium_gm_mase", "medium_gm_crps", "long_gm_mase", "long_gm_crps"])
        for k, d, sha, m, c, n, t in rows:
            w.writerow([Path(run_dir).name, k, d, sha, m, c, n] + [x for term in ("short", "medium", "long")
                                                                     for x in t.get(term, ("", "", ""))[:2]])
    for k in sorted({r[0] for r in rows}):
        green = [refs.get((s, k)) for s in REFS[:2]]
        mean = None if None in green else tuple((a + b) / 2 for a, b in zip(*green))
        print(f"== stop {k}k")
        print(f"{'':34} {'GM-MASE':>8} {'GM-CRPS':>8} {'gap MASE':>9} {'gap CRPS':>9}")
        for r in [r for r in rows if r[0] == k]:
            gaps = ("", "") if mean is None else (f"{r[3] - mean[0]:+.4f}", f"{r[4] - mean[1]:+.4f}")
            print(f"{'run, ' + r[1] + ' (' + r[2] + ')':34} {r[3]:8.4f} {r[4]:8.4f} {gaps[0]:>9} {gaps[1]:>9}")
        if mean:
            print(f"{'dark green, mean of 2 seeds':34} {mean[0]:8.4f} {mean[1]:8.4f}")
        for s in REFS:
            if (s, k) in refs:
                print(f"{SHORT[s]:34} {refs[(s, k)][0]:8.4f} {refs[(s, k)][1]:8.4f}")
        print(f"noise of the rule: {NOISE['gm_mase']} GM-MASE, {NOISE['gm_crps']} GM-CRPS")


if __name__ == "__main__":
    main()
