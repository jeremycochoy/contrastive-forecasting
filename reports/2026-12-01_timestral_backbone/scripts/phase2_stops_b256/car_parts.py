"""cf#513, 2026-12-16: the CRPS of car_parts/M/short at the context 8,192 for one stop of a run with the EMA ramp and for the
width-192 run with the EMA fixed at the same step (the orchestrator asks it with each stop).
    python3 car_parts.py <rep0|rep1c> <k>
"""
import csv
import sys

CF = "/home/jupyter/cf_runs/cf-513"
RUNS = {"rep0": "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
        "rep1c": "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"}
FIXED = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
COL = "eval_metrics/mean_weighted_sum_quantile_loss"
run, k = RUNS[sys.argv[1]], int(sys.argv[2])
sha = "04a7ce72" if k == 10 else "384eda78"


def crps(r, s):
    p = f"{CF}/{r}/eval/{k}k/b4_{s}/gift_eval_results/all_results.csv"
    for row in csv.DictReader(open(p)):
        if row["dataset"] == "car_parts/M/short":
            return float(row[COL])


print(f"car_parts/M/short CRPS at 8,192: EMA ramp {crps(run, '3c5e53e4'):.4g}, EMA fixed {crps(FIXED, sha):.4g}")
