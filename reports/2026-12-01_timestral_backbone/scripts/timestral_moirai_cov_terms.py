"""The scores of Timestral arm 3 (synthetic8h_moirai_cov_32k) at each scored step, overall and by term.

    python3 timestral_moirai_cov_terms.py   # on elisa, from reports/2026-12-01_timestral_backbone/scripts/

Writes results/timestral_synthetic8h_moirai_cov_32k_terms.csv, in the format of
results/timestral_synthetic8h_const_terms.csv: one row for each scored step and each term (all,
short, medium, long), with the columns stop_k, term, gm_mase, gm_crps, source. GM-MASE and GM-CRPS
are the geometric means, over the 97 configurations of the term, of the MASE and of the CRPS of
all_results.csv, each divided by the value of the seasonal naive (summary() of score.py).
The step 0 row set: arm 3 starts from the 80k save of synthetic8h_const, so its scores at step 0
are those of synthetic8h_const-step80000. The script checks each (gm_mase, gm_crps) of a step
against the gm_relative values of summary.csv in the same folder, to the 4th decimal.
"""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # reports/2026-12-01_timestral_backbone
NAIVE = EXP.parent.parent / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
RUNS = Path("/home/jupyter/rnd_runs")
STEPS = [(0, "timestral-reproduction-1/score_runs_box/synthetic8h_const-step80000")] + [
    (k, f"timestral-reproduction-25/score_runs_box/synthetic8h_moirai_cov_32k-step{k * 1000}")
    for k in range(10, 81, 10)]
MASE = "eval_metrics/MASE[0.5]"
CRPS = "eval_metrics/mean_weighted_sum_quantile_loss"
OUT = EXP / "results" / "timestral_synthetic8h_moirai_cov_32k_terms.csv"


def read_rows(path):
    with open(path) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def gm(naive, model, names, column):
    return math.exp(sum(math.log(float(model[n][column]) / float(naive[n][column])) for n in names)
                    / len(names))


def main():
    naive = read_rows(NAIVE)
    rows = []
    for stop_k, folder in STEPS:
        model = read_rows(RUNS / folder / "all_results.csv")
        assert len(model) == 97, (folder, len(model))
        with open(RUNS / folder / "summary.csv") as f:
            summary = {row["term"]: row for row in csv.DictReader(f)}
        for term in ("all", "short", "medium", "long"):
            names = list(model) if term == "all" else [n for n in model if n.endswith("/" + term)]
            mase, crps = gm(naive, model, names, MASE), gm(naive, model, names, CRPS)
            assert round(mase, 4) == round(float(summary[term]["gm_relative_mase"]), 4), (folder, term)
            assert round(crps, 4) == round(float(summary[term]["gm_relative_crps"]), 4), (folder, term)
            rows.append((stop_k, term, f"{mase:.4f}", f"{crps:.4f}", f"{folder}/all_results.csv"))
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stop_k", "term", "gm_mase", "gm_crps", "source"])
        writer.writerows(rows)
    print("wrote", OUT, f"({len(rows)} rows)")


if __name__ == "__main__":
    main()
