"""The certainty that dark green trained on the data of the Timestral composite run (#489)
is worse than the two dark green trainings, at 166k steps and at the best checkpoint.

The best checkpoint of a run: its stop with the lowest GM-MASE, of the 8 stops, for both
metrics. The gap: the score of the run minus the mean of the scores of the two dark green
trainings, at 166k steps, or each run at its own best checkpoint.

The certainty that the run is worse: the share of 100,000 draws of the GIFT-Eval datasets
in which its gap is positive (best_checkpoint.py of #482). A draw takes 23 datasets with
replacement (a dataset keeps all its configurations, and the 6 M4 sets are one dataset),
and selects the best checkpoint of each run again. It gives the effect of the choice of
the datasets. It does not give the effect of a second training: the noise of one training
(score_table.py) does that. As a comparison, the line of seed 2 has the certainty that it
is worse than seed 1.

Inputs (read only): the result rows of the run (results/per_config/ of this report), of
the two dark green trainings (their score folders) and of the seasonal naive (gm_crps.py
of #482).
Output: results/certainty.csv.
Usage: python3 certainty.py [--out <report folder>] [--draws 100000]
"""
import argparse
import csv
import importlib.util
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ABLATIONS = HERE.parents[1] / "2026-11-27_paper_ablations"
RUN = "g166b_w320e6f6_timestral_mix"
STOPS = [10, 25, 50, 75, 100, 125, 150, 166]
SEED1 = ("/home/jupyter/cf_runs/hp64/ff/heads/eval/g166b_w320e6f6_lr1em3_tau99995_bs256_"
         "rep01_sigfix_ss_sphere_align10_rollfix_wu10k_bb{k}k_h30k_control/gift/all_results.csv")
SEED2 = ("/home/jupyter/cf_runs/cf-482/ff/heads/eval/g166b_w320e6f6_ab00_ref_seed2_bb{k}k"
         "_h30k_control/gift/all_results.csv")
DRAWS, SEED = 100_000, 489
REFERENCES = ["Dark green, seed 1", "Dark green, seed 2"]  # the first two runs of each array


def load_gm():
    spec = importlib.util.spec_from_file_location("gm_crps_482_certainty",
                                                  ABLATIONS / "scripts" / "gm_crps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GM = load_gm()
COLUMNS = {"gm_mase": GM.MASE, "gm_crps": GM.CRPS}


def dataset(config):
    """The dataset of a configuration: the name before "/", and "m4" for the M4 sets."""
    name = config.split("/")[0]
    return "m4" if name.startswith("m4_") else name


def percent(value):
    """A certainty from 0 to 1 as a percentage: one decimal above 95 % and below 5 %."""
    value = 100 * value
    if value > 99.9 or value < 0.1:
        return ">99.9 %" if value > 99.9 else "<0.1 %"
    return f"{value:.1f} %" if value > 95 or value < 5 else f"{value:.0f} %"


def run_list(a):
    """The runs: [(name, path pattern)], the two dark green trainings first."""
    return [(REFERENCES[0], a.seed1), (REFERENCES[1], a.seed2),
            ("Timestral data", str(a.per_config / (RUN + "_bb{k}k.csv")))]


def log_sums(path, naive, names):
    """{metric: the sum of log(score / naive) over the configurations of each dataset}."""
    sums = {metric: dict.fromkeys(names, 0.0) for metric in COLUMNS}
    results = GM.read(path)
    if set(results) != set(naive):
        raise SystemExit(f"{path} has {len(results)} configurations, "
                         f"the seasonal naive {len(naive)}")
    for config, row in results.items():
        for metric, column in COLUMNS.items():
            sums[metric][dataset(config)] += math.log(float(row[column])
                                                      / float(naive[config][column]))
    return {metric: list(s.values()) for metric, s in sums.items()}


def load_sums(runs, naive):
    """({metric: array (run, stop, dataset)}, the configurations of each dataset)."""
    names = sorted({dataset(config) for config in naive})
    counts = np.array([sum(dataset(config) == name for config in naive) for name in names],
                      float)
    cells = [[log_sums(Path(pattern.format(k=k)), naive, names) for k in STOPS]
             for _, pattern in runs]
    return {m: np.array([[cell[m] for cell in row] for row in cells]) for m in COLUMNS}, counts


def compare(sums, counts, weights):
    """{metric: {"166k": (run, draw), "best": (run, draw)}}, and the best stop of each run."""
    scores = {m: np.exp(s @ weights.T / (counts @ weights.T)) for m, s in sums.items()}
    best = scores["gm_mase"].argmin(axis=1)
    return {m: {"166k": v[:, -1], "best": np.take_along_axis(v, best[:, None], axis=1)[:, 0]}
            for m, v in scores.items()}, best


def gaps(values):
    """Each run minus the mean of the two dark green trainings, in each draw."""
    return values[2:] - values[:2].mean(axis=0)


def cells(seen, drawn, i, place):
    """The score of run i at one place, with its gap and its certainty."""
    out = {f"at_{place}": f"{seen[place][i, 0]:.6f}"}
    if i == 1:
        out[f"certainty_{place}"] = f"{(drawn[place][1] > drawn[place][0]).mean():.5f}"
    elif i >= 2:
        out[f"gap_{place}"] = f"{gaps(seen[place])[i - 2, 0]:+.6f}"
        out[f"certainty_{place}"] = f"{(gaps(drawn[place])[i - 2] > 0).mean():.5f}"
    return out


def table(runs, sums, counts, draws):
    """One line per metric and run: its scores, gaps and certainties, and its best stop."""
    weights = np.random.default_rng(SEED).multinomial(len(counts),
                                                      [1 / len(counts)] * len(counts),
                                                      size=draws)
    seen, stops = compare(sums, counts, np.ones((1, len(counts))))
    drawn, _ = compare(sums, counts, weights.astype(float))
    return [dict(metric=metric, name=name, best_stop_k=STOPS[stops[i, 0]],
                 **cells(seen[metric], drawn[metric], i, "166k"),
                 **cells(seen[metric], drawn[metric], i, "best"))
            for metric in COLUMNS for i, (name, _) in enumerate(runs)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed1", default=SEED1, help="the result rows pattern of seed 1")
    p.add_argument("--seed2", default=SEED2, help="the result rows pattern of seed 2")
    p.add_argument("--per-config", type=Path, default=HERE.parent / "results" / "per_config")
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--draws", type=int, default=DRAWS)
    a = p.parse_args(argv)
    runs = run_list(a)
    sums, counts = load_sums(runs, GM.naive_rows())
    lines = table(runs, sums, counts, a.draws)
    path = a.out / "results" / "certainty.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "name", "at_166k", "gap_166k",
                                               "certainty_166k", "best_stop_k", "at_best",
                                               "gap_best", "certainty_best"])
        writer.writeheader()
        writer.writerows(lines)
    print(f"{len(counts)} datasets, {a.draws} draws; wrote {path}")
    for line in lines:
        sure = {k: percent(float(line[k])) for k in ("certainty_166k", "certainty_best")
                if line.get(k)}
        print({**{k: v for k, v in line.items() if "certainty" not in k}, **sure})


if __name__ == "__main__":
    main()
