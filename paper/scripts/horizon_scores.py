"""GM-MASE and GM-CRPS of each GIFT-Eval term (short, medium, long) for the
runs of the paper, at each scored stop: Appendix D.

Reads the per-configuration GIFT-Eval results of the runs from a copy of
elisa:/home/jupyter/cf_runs (cf-482/ff/heads/eval/<run>_bb<k>k_h30k_control/
gift/all_results.csv and the same path under hp64/), the Moirai-style model
at width 384 (reports/2026-09-06_moirai_small_size/results/per_config/radar/
moirai421ew_native<k>k.csv) and paper/data/gift_eval/seasonal_naive.csv.
Writes paper/data/horizon/gm_by_term.csv. The term "all" holds the 97
configurations and must give the scores of Tables 1 and 2.
Usage: python3 paper/scripts/horizon_scores.py --runs <copy of cf_runs>
"""
import argparse
import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAIVE = REPO / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
MOIRAI = ("reports/2026-09-06_moirai_small_size/results/per_config/radar/"
          "moirai421ew_native{k}k.csv")
OUT = REPO / "paper" / "data" / "horizon" / "gm_by_term.csv"
METRICS = {"gm_mase": "eval_metrics/MASE[0.5]",
           "gm_crps": "eval_metrics/mean_weighted_sum_quantile_loss"}
STOPS = [10, 25, 50, 75, 100, 125, 150, 166]
TERMS = ["all", "short", "medium", "long"]
REF = "g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k"
TAU03 = "g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k"
# (series, run, folder of the run); the ablations carry their names of Table 2
ABLATIONS = [
    ("ab01_no_synth", "No synthetic series"),
    ("ab02_no_crossfade", "No crossfade series"),
    ("ab03_no_mixup", "No mixup"),
    ("ab04_instnorm", "Instance normalisation"),
    ("ab05_no_timescale", "No time-scale embedding"),
    ("ab06_timesfm_patch", "Residual block of TimesFM"),
    ("ab07_no_sphere", "No sphere"),
    ("ab08_no_conv", "No convolution"),
    ("ab09_no_dropkey", "No DropKey"),
    ("ab10_no_dropout", "No dropout"),
    ("ab11_no_ema", "Student targets with stop-gradient"),
    ("ab12_no_sigreg_e", "No SIGReg on e"),
    ("ab13_no_sigreg_h", "No SIGReg on h"),
    ("ab14_no_lrep", "No L_rep"),
    ("ab15_align_d1", "L_align at distance 1 only"),
    ("ab16_no_ema_no_lrep", "EMA teacher and L_rep removed"),
    ("ab17_no_sigreg", "No SIGReg at all"),
]
SERIES = [("Reference, seed 1", REF, "hp64"),
          ("Reference, seed 2", "g166b_w320e6f6_ab00_ref_seed2", "cf-482"),
          ("Single contrastive loss", TAU03, "hp64")] + [
    (name, f"g166b_w320e6f6_{ab}", "cf-482") for ab, name in ABLATIONS]


def read(path):
    with open(path) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def gm_relative(results, naive, column, term):
    """Geometric mean over the configurations of the term of the value of the
    run divided by the value of seasonal naive, and the count."""
    logs = [math.log(float(row[column]) / float(naive[config][column]))
            for config, row in results.items()
            if term == "all" or config.split("/")[-1] == term]
    return math.exp(sum(logs) / len(logs)), len(logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, required=True)
    runs = parser.parse_args().runs
    naive = read(NAIVE)
    sources = [(series, run, {k: runs / folder / "ff" / "heads" / "eval"
                              / f"{run}_bb{k}k_h30k_control" / "gift" / "all_results.csv"
                              for k in STOPS}) for series, run, folder in SERIES]
    sources.append(("Moirai-style, value space", "cf421ew_moirai_k3",
                    {k: REPO / MOIRAI.format(k=k) for k in STOPS}))
    lines = []
    for series, run, paths in sources:
        for k, path in paths.items():
            results = read(path)
            assert len(results) == 97, (path, len(results))
            for term in TERMS:
                line = dict(series=series, run=run, stop_k=k, term=term)
                for name, column in METRICS.items():
                    value, line["configs"] = gm_relative(results, naive, column, term)
                    line[name] = round(value, 6)
                lines.append(line)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["series", "run", "stop_k", "term", "configs",
                                               "gm_mase", "gm_crps"])
        writer.writeheader()
        writer.writerows(lines)
    print(f"wrote {OUT}: {len(lines)} lines")


if __name__ == "__main__":
    main()
