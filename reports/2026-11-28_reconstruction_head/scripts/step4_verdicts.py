"""The verdict of each run with the selected head, by the rule of #482 (#486, step 4).

The rule and its code are those of verdict_table.py of #482 (noise(), gap(),
verdict() and rows_of()). The gap of a run at a stop is the run minus the mean
of the two reference trainings at that stop. A run is "worse" when its smallest
gap from 50k on is above the noise of one training, "better" when its largest
gap from 50k on is below minus the noise, and "no clear difference" otherwise.
The noise is that of the selected head: noise() on the two references of
results/step4_scores.csv. The script stops when it is not the noise of
results/step4_noise.csv (4 decimals).

Next to it, the verdict of the attention head:
  - an ablation: the column verdict of results/verdict_table.csv of #482.
  - tau 0.3, not a row of that table: the same rule on results/gm_crps.csv of
    #482 (the attention head and its noise), when that file has the 8 stops of
    the run. Else the cell is empty.
To check this second path, the script gives the 14 rows of the ablations in
verdict_table.csv of #482 again from gm_crps.csv. It stops when a cell differs.

Inputs: results/step4_scores.csv and results/step4_noise.csv, and
results/gm_crps.csv and results/verdict_table.csv of #482.
Output: results/step4_verdicts.csv, one line for each metric and run (not the
two references): the columns of verdict_table.csv of #482 (the column row is
empty for tau 0.3), then verdict_attention_head and attention_source (the file
of #482 that gives it).

Usage: python3 step4_verdicts.py [--scores <csv>] [--out <report folder>]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from step4_noise import (ABLATIONS, METRICS, SEED1, SEED2,  # noqa: E402
                         references, verdict_table)

RULE = verdict_table()  # verdict_table.py of #482
STOPS = [10, 25, 50, 75, 100, 125, 150, 166]
ATTENTION = ABLATIONS / "results" / "gm_crps.csv"
TABLE_482 = ABLATIONS / "results" / "verdict_table.csv"


def runs_of(path):
    """{series: run} of a score table, in the order of the file."""
    with open(path) as f:
        return dict((r["series"], r["run"]) for r in csv.DictReader(f))


def row_of(run):
    """The row of the run in #482, or None (tau 0.3)."""
    found = re.search(r"_ab(\d\d)_", run)
    return int(found[1]) if found else None


def rule_lines(path, series, metric, key):
    """The lines of rows_of() for one run of a score table: row (``key``),
    stop_k, value, ref (seed 1) and ref2 (seed 2) at each stop of the run."""
    refs = {line["stop_k"]: line for line in references(path, metric)}
    with open(path) as f:
        mine = {int(r["stop_k"]): float(r[metric]) for r in csv.DictReader(f)
                if r["series"] == series}
    return [dict(row=key, stop_k=k, value=v, ref=refs.get(k, {}).get("ref"),
                 ref2=refs.get(k, {}).get("ref2")) for k, v in sorted(mine.items())]


def verdict_row(path, series, run, metric, name):
    """The line of verdict_table.py of one run: its gaps against the two
    references of the same table, and the noise of that table."""
    level, stops = RULE.noise(references(path, metric))
    key = row_of(run) or 0
    lines = rule_lines(path, series, metric, key)
    (line,) = RULE.rows_of(lines, level, stops, {key: name})
    line["row"] = row_of(run) or ""
    return dict(metric=metric, **line)


def table_482():
    """{(metric, row): line} of verdict_table.csv of #482."""
    with open(TABLE_482) as f:
        return {(r["metric"], int(r["row"])): r for r in csv.DictReader(f)}


def noise_486(path):
    """{metric: noise} of the selected head in step4_noise.csv."""
    with open(path) as f:
        return {r["metric"]: r["noise"] for r in csv.DictReader(f)
                if r["head"] == "new head"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", type=Path, default=HERE.parent / "results" / "step4_scores.csv")
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    labels, old = RULE.load_labels(), table_482()
    noise = noise_486(a.out / "results" / "step4_noise.csv")
    attention_runs = runs_of(ATTENTION)
    out = []
    for metric in METRICS:
        level = RULE.noise(references(a.scores, metric))[0]
        if f"{level:.4f}" != noise[metric]:
            raise SystemExit(f"{metric}: noise {level:.4f} of the selected head, "
                             f"step4_noise.csv has {noise[metric]}")
        for series, run in runs_of(a.scores).items():
            if series in (SEED1, SEED2):
                continue
            row = row_of(run)
            name = labels[row] if row else series
            line = verdict_row(a.scores, series, run, metric, name)
            if row:
                check = verdict_row(ATTENTION, series, run, metric, name)
                for column, value in check.items():
                    if str(value) != old[metric, row][column]:
                        raise SystemExit(f"{name}, {metric}: {column} {value} from "
                                         f"gm_crps.csv, {old[metric, row][column]} in "
                                         f"verdict_table.csv of #482")
                attention, source = old[metric, row]["verdict"], "verdict_table.csv"
            elif attention_runs.get(series) == run and [
                    l["stop_k"] for l in rule_lines(ATTENTION, series, metric, 0)] == STOPS:
                attention = verdict_row(ATTENTION, series, run, metric, name)["verdict"]
                source = "gm_crps.csv"
            else:
                attention, source = "", ""
                print(f"{name}, {metric}: gm_crps.csv of #482 has not the 8 stops, "
                      f"no verdict of the attention head")
            out.append(dict(line, verdict_attention_head=attention,
                            attention_source=source))
    path = a.out / "results" / "step4_verdicts.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for line in out:
        mark = "" if line["verdict"] == line["verdict_attention_head"] else "  <- differs"
        print(f"{line['metric']}  {line['name']:28s} selected head: {line['verdict']:20s} "
              f"attention head: {line['verdict_attention_head']}{mark}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
