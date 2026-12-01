"""The agreement of the two heads on the same checkpoints (#486, step 4).

A checkpoint is one stop of one run. The scores of the two heads:
  - the new head: results/step4_scores.csv (collect_step4.py)
  - the attention head: results/gm_crps.csv of #482
For GM-MASE and GM-CRPS, on the checkpoints that both heads scored:
  - the Spearman rank correlation of the checkpoints between the two heads,
    over all the stops and over the stops from 50k on (the start of the noise
    rule of #482). The two reference trainings together have their own
    lines. When other runs (tau 0.3, the ablations) have the scores of both
    heads, each run alone has its lines (the series in the column runs), and
    the lines "all runs" take all the checkpoints together.
  - the gap at each checkpoint: new head minus attention head. Lower is
    better, so a positive gap means that the new head is worse. The flag
    above_noise is "yes" when the absolute gap is above the noise of one
    training of results/step4_noise.csv (step4_noise.py). The noise is the
    smaller noise of the two heads, so the flag is the stricter one.

Outputs, in results/ of the report folder:
  step4_agreement.csv  one line for each metric, set of runs and set of
                       stops: metric, runs, stops, checkpoints, spearman
                       (4 decimals), noise, above_noise ("<n> of <m>")
  step4_head_gaps.csv  one line for each metric and checkpoint: metric,
                       series, run, stop_k, new_head, attention_head, gap
                       (6 decimals), noise, above_noise (yes or no)

The script stops with an error when a table has two lines of one checkpoint,
or when the two heads have a different number of configs at a checkpoint.

Usage:  python3 step4_agreement.py [--scores <csv>] [--attention <gm_crps.csv>]
            [--noise <step4_noise.csv>] [--out <report folder>]
"""
import argparse
import csv
import math
import sys
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from step4_noise import ABLATIONS, SEED1, SEED2, verdict_table  # noqa: E402

FROM_STOP = verdict_table().FROM_STOP  # 50, the start of the noise rule of #482
METRICS = ["gm_mase", "gm_crps"]
REFERENCES = (SEED1, SEED2)


def checkpoints(path):
    """{(run, stop_k): line} of a score table."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["run"], int(r["stop_k"]))
            if key in out:
                raise SystemExit(f"{path}: two lines of {key[0]} at {key[1]}k")
            out[key] = r
    return out


def noises(path):
    """{metric: the smaller noise of the two heads} of step4_noise.csv."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["metric"] not in out or float(r["noise"]) < float(out[r["metric"]]):
                out[r["metric"]] = r["noise"]
    return out


def gap_lines(new, attention, noise):
    """One line for each metric and checkpoint that both heads scored: the
    references first (seed 1, then seed 2), then the other runs."""
    def order(key):
        series = new[key]["series"]
        rank = REFERENCES.index(series) if series in REFERENCES else len(REFERENCES)
        return rank, key
    keys = sorted(new.keys() & attention.keys(), key=order)
    for key in keys:
        if new[key]["configs"] != attention[key]["configs"]:
            raise SystemExit(f"{key[0]} at {key[1]}k: {new[key]['configs']} configs "
                             f"(new head), {attention[key]['configs']} (attention head)")
    lines = []
    for metric in METRICS:
        level = noise.get(metric)
        for key in keys:
            n, a = float(new[key][metric]), float(attention[key][metric])
            gap = round(n - a, 6)
            flag = "" if level is None else "yes" if abs(gap) > float(level) else "no"
            lines.append({"metric": metric, "series": new[key]["series"], "run": key[0],
                          "stop_k": key[1], "new_head": f"{n:.6f}",
                          "attention_head": f"{a:.6f}", "gap": f"{gap:+.6f}",
                          "noise": level or "", "above_noise": flag})
    return lines


def rank_lines(gaps):
    """One line for each metric, set of runs and set of stops: the two
    references together, then each run alone, then all runs."""
    sets = [("the two references", lambda line: line["series"] in REFERENCES)]
    if any(line["series"] not in REFERENCES for line in gaps):
        sets += [(series, lambda line, series=series: line["series"] == series)
                 for series in dict.fromkeys(line["series"] for line in gaps)]
        sets.append(("all runs", lambda line: True))
    out = []
    for metric in METRICS:
        for runs, keep in sets:
            for stops, start in (("all", 0), (f"from {FROM_STOP}k on", FROM_STOP)):
                chosen = [line for line in gaps if line["metric"] == metric
                          and keep(line) and line["stop_k"] >= start]
                rho = spearmanr([float(line["new_head"]) for line in chosen],
                                [float(line["attention_head"]) for line in chosen])[0] \
                    if len(chosen) >= 3 else math.nan
                flags = [line["above_noise"] for line in chosen if line["above_noise"]]
                out.append({"metric": metric, "runs": runs, "stops": stops,
                            "checkpoints": len(chosen),
                            "spearman": "" if math.isnan(rho) else f"{rho:.4f}",
                            "noise": chosen[0]["noise"] if chosen else "",
                            "above_noise": f"{flags.count('yes')} of {len(flags)}"
                            if flags else ""})
    return out


def write(path, lines):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", type=Path, default=HERE.parent / "results" / "step4_scores.csv")
    p.add_argument("--attention", type=Path, default=ABLATIONS / "results" / "gm_crps.csv")
    p.add_argument("--noise", type=Path, default=HERE.parent / "results" / "step4_noise.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    new, attention = checkpoints(a.scores), checkpoints(a.attention)
    gaps = gap_lines(new, attention, noises(a.noise))
    if not gaps:
        raise SystemExit("no checkpoint has the scores of both heads")
    for run, k in sorted(new.keys() - attention.keys()):
        print(f"no score of the attention head: {run} at {k}k")
    ranks = rank_lines(gaps)
    for r in ranks:
        print(f"{r['metric']}, {r['runs']}, stops {r['stops']}: Spearman {r['spearman']} "
              f"({r['checkpoints']} checkpoints), {r['above_noise']} gaps above the "
              f"noise {r['noise']}")
    for line in gaps:
        if line["above_noise"] == "yes":
            print(f"  above the noise: {line['metric']}, {line['series']} at "
                  f"{line['stop_k']}k, gap {line['gap']}")
    results = a.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    write(results / "step4_agreement.csv", ranks)
    write(results / "step4_head_gaps.csv", gaps)


if __name__ == "__main__":
    main()
