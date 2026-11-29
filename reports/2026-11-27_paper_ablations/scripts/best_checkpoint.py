"""Each ablation against the reference at 166k steps and at its best checkpoint (#482), with the
certainty that the change is worse.

The best checkpoint of a run: its stop with the lowest GM-MASE, of its 8 stops, for both metrics.
The gap of a row: its score minus the mean of the scores of the two references, at 166k steps, or
each run at its own best checkpoint.

The certainty that a row is worse: the share of 100,000 draws of the GIFT-Eval datasets in which
its gap is positive. A draw takes 23 datasets with replacement (a dataset keeps all its
configurations, and the 6 M4 sets are one dataset), and selects the best checkpoint of each run
again. It gives the effect of the choice of the datasets. It does not give the effect of a second
training: the noise of one training (verdict_table.py) does that. As a comparison, the line of the
second reference has the certainty that it is worse than the first one, with the same recipe.

Inputs (read only): the per-configuration results of the runs and the seasonal naive (gm_crps.py).
Output: results/best_checkpoint.csv.
Usage: python3 best_checkpoint.py [--out <report folder>] [--draws 100000]
"""
import argparse
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DRAWS, SEED = 100_000, 482
REFERENCES = ["Reference, seed 1", "Reference, seed 2"]  # the first two runs of each array


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_482", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GM, RUNS, ABL = load_script("gm_crps"), load_script("make_runs"), load_script("plot_ablations")
COLUMNS = {"gm_mase": GM.MASE, "gm_crps": GM.CRPS}


def dataset(config):
    """The dataset of a configuration: the name before "/", and "m4" for the M4 sets."""
    name = config.split("/")[0]
    return "m4" if name.startswith("m4_") else name


def percent(text):
    """A certainty from 0 to 1 as a percentage: one decimal above 95 % and below 5 %, a limit at each end."""
    value = 100 * float(text)
    if value > 99.9 or value < 0.1:
        return ">99.9 %" if value > 99.9 else "<0.1 %"
    return f"{value:.1f} %" if value > 95 or value < 5 else f"{value:.0f} %"


def run_list():
    """The runs: [(row or "", name, score folder, run)], the two references first."""
    out = [("", REFERENCES[0], GM.HP64, RUNS.REF), ("", REFERENCES[1], GM.CF482, ABL.REF2)]
    return out + [(row[0], GM.plain(ABL.LABELS[row[0]]), GM.CF482, RUNS.run_name(row[0], row[1]))
                  for row in RUNS.ROWS]


def log_sums(path, naive, names):
    """{metric: the sum of log(score / seasonal naive) over the configurations of each dataset}."""
    sums = {metric: dict.fromkeys(names, 0.0) for metric in COLUMNS}
    results = GM.read(path)
    if set(results) != set(naive):
        raise SystemExit(f"{path} has {len(results)} configurations, the seasonal naive {len(naive)}")
    for config, row in results.items():
        for metric, column in COLUMNS.items():
            ratio = float(row[column]) / float(naive[config][column])
            sums[metric][dataset(config)] += math.log(ratio)
    return {metric: list(s.values()) for metric, s in sums.items()}


def load_sums(runs, naive):
    """({metric: array (run, stop, dataset)} of the log sums, the configurations of each dataset)."""
    names = sorted({dataset(config) for config in naive})
    counts = np.array([sum(dataset(config) == name for config in naive) for name in names], float)
    cells = [[log_sums(Path(ff) / "heads" / "eval" / f"{run}_bb{k}k_h30k_control" / "gift" / "all_results.csv",
                       naive, names) for k in ABL.STOPS] for _, _, ff, run in runs]
    return {m: np.array([[cell[m] for cell in row] for row in cells]) for m in COLUMNS}, counts


def compare(sums, counts, weights):
    """The scores of each run in each draw (weights: one line per draw, one number per dataset):
    {metric: {"166k": (run, draw), "best": (run, draw)}}, and the best stop index of each run."""
    scores = {m: np.exp(s @ weights.T / (counts @ weights.T)) for m, s in sums.items()}
    best = scores["gm_mase"].argmin(axis=1)
    return {m: {"166k": v[:, -1], "best": np.take_along_axis(v, best[:, None], axis=1)[:, 0]}
            for m, v in scores.items()}, best


def gaps(values):
    """Each row minus the mean of the two references (the first two runs), in each draw."""
    return values[2:] - values[:2].mean(axis=0)


def cells(seen, drawn, i, place):
    """The score of run i at one place, with its gap and its certainty (none for the first reference,
    and the certainty against the first reference for the second one)."""
    out = {f"at_{place}": f"{seen[place][i, 0]:.6f}"}
    if i == 1:
        out[f"certainty_{place}"] = f"{(drawn[place][1] > drawn[place][0]).mean():.5f}"
    elif i >= 2:
        out[f"gap_{place}"] = f"{gaps(seen[place])[i - 2, 0]:+.6f}"
        out[f"certainty_{place}"] = f"{(gaps(drawn[place])[i - 2] > 0).mean():.5f}"
    return out


def table(runs, sums, counts, draws):
    """One line per metric and run: its scores, gaps and certainties, and its best stop."""
    weights = np.random.default_rng(SEED).multinomial(len(counts), [1 / len(counts)] * len(counts), size=draws)
    seen, stops = compare(sums, counts, np.ones((1, len(counts))))
    drawn, _ = compare(sums, counts, weights.astype(float))
    return [dict(metric=metric, row=row, name=name, best_stop_k=ABL.STOPS[stops[i, 0]],
                 **cells(seen[metric], drawn[metric], i, "166k"), **cells(seen[metric], drawn[metric], i, "best"))
            for metric in COLUMNS for i, (row, name, _, _) in enumerate(runs)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--draws", type=int, default=DRAWS)
    a = p.parse_args(argv)
    runs = run_list()
    sums, counts = load_sums(runs, GM.naive_rows())
    lines = table(runs, sums, counts, a.draws)
    path = a.out / "results" / "best_checkpoint.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "row", "name", "at_166k", "gap_166k", "certainty_166k",
                                               "best_stop_k", "at_best", "gap_best", "certainty_best"])
        writer.writeheader()
        writer.writerows(lines)
    print(f"{len(counts)} datasets, {a.draws} draws; wrote {path}")


if __name__ == "__main__":
    main()
