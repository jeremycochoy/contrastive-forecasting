"""Collect the raw results of the search of #486 after the trial.

Reads the folders of run_search.sh (the base folders) and the attention head
(CONTROL of compile_trial.py). Writes into the report folder:
  results/search_losses.csv      one row for each 100 steps. ``step`` is the
                                 last step of the 100. Each other column is
                                 the mean loss on f^(0) of these steps: one
                                 for the head seed 20260722 of each variation
                                 of the search, and one for the attention
                                 head (its own training). All heads read the
                                 same stream, so a row holds the same batches.
  results/search_per_config.csv  the columns variation, seed, config, mase
                                 (MASE[0.5]) and crps (the column
                                 mean_weighted_sum_quantile_loss), 97 rows for
                                 each scored head and for the attention head.
                                 With paper/data/gift_eval/seasonal_naive.csv,
                                 src/gift_scores.py gives each GM value of
                                 search_scores.csv again.
The script stops, with the name, at a loss file that does not have the steps
1 to 30,000, or at a head that does not have the 97 configs of the attention
head.

Usage:  python3 collect_search.py --out <report folder> <base folder> ...
"""
import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path[:0] = [str(REPO), str(HERE)]

from compile_trial import CONTROL  # noqa: E402
from make_jobs import SEEDS  # noqa: E402
from src.gift_scores import CRPS_COLUMN, MASE_COLUMN, read_column  # noqa: E402

STEPS = 30000
EVERY = 100
ATTENTION = "attention head"


def f0_losses(path):
    """The loss on f^(0) of each step 1 .. STEPS of one run."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if [int(r["step"]) for r in rows] != list(range(1, STEPS + 1)):
        raise SystemExit(f"{path.name}: the steps are not 1 to {STEPS}")
    return [float(r.get("loss_f0") or r["loss"]) for r in rows]


def block_means(losses):
    """The mean of each EVERY steps."""
    return [statistics.fmean(losses[i:i + EVERY])
            for i in range(0, STEPS, EVERY)]


def config_rows(name, seed, gift, configs):
    """``[variation, seed, config, mase, crps]`` of each config of one head."""
    table = gift / "all_results.csv"
    mase, crps = (read_column(table, c) for c in (MASE_COLUMN, CRPS_COLUMN))
    if mase.keys() != configs:
        raise SystemExit(f"{name}_s{seed}: not the {len(configs)} configs of "
                         f"the attention head")
    return [[name, seed, c, mase[c], crps[c]] for c in sorted(configs)]


def scored_heads(bases):
    """``(variation, seed, folder)`` of each scored head of the folders."""
    heads = []
    for base in bases:
        for folder in sorted(Path(base).glob("heads/*")):
            if (folder / "gift" / "all_results.csv").is_file():
                name = re.search(r"_h30k_(.+)_s(\d+)$", folder.name)
                heads.append((name[1], name[2], folder))
    return heads


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {path}")


def collect_search(bases, out):
    heads = scored_heads(bases)
    configs = read_column(CONTROL / "gift" / "all_results.csv",
                          MASE_COLUMN).keys()
    (control,) = CONTROL.glob("qhead_*_losses.csv")
    first = [(name, folder) for name, seed, folder in heads
             if seed == str(SEEDS[0])]
    curves = {name: block_means(f0_losses(
        folder / f"qhead_{folder.name}_losses.csv")) for name, folder in first}
    if len(curves) != len(first):
        raise SystemExit(f"two heads of a variation have the seed {SEEDS[0]}")
    curves[ATTENTION] = block_means(f0_losses(control))
    results = Path(out) / "results"
    write_csv(results / "search_losses.csv", ["step", *curves],
              [[(i + 1) * EVERY, *(f"{v[i]:.6f}" for v in curves.values())]
               for i in range(STEPS // EVERY)])
    rows = [row for name, seed, folder in heads
            for row in config_rows(name, seed, folder / "gift", configs)]
    rows += config_rows(ATTENTION, str(SEEDS[0]), CONTROL / "gift", configs)
    write_csv(results / "search_per_config.csv",
              ["variation", "seed", "config", "mase", "crps"], rows)
    print(f"{len(heads)} heads of the search and the attention head")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="the report folder")
    p.add_argument("bases", nargs="+")
    a = p.parse_args(argv)
    collect_search(a.bases, a.out)


if __name__ == "__main__":
    main()
