"""Compare a score of a run of cf#513 with the references of #486, configuration by configuration, at one
stop: the geometric mean of the ratios run / reference (equal to the ratio of the GM values, because the
seasonal naive cancels), the count of the configurations where the run is lower, and the same for each
term. The references: the per-configuration files of reports/2026-11-28_reconstruction_head/results/
step4_per_config/ (dark green seed 1 and seed 2, tau 0.3).
    python3 per_config.py <all_results.csv of the run> <step4_per_config folder> <stop in thousands>
"""
import csv
import math
import sys

REFS = {"dark green seed 1": "g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k.csv",
        "dark green seed 2": "g166b_w320e6f6_ab00_ref_seed2.csv",
        "tau 0.3": "g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k.csv"}
run = {}
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        run[r["dataset"]] = (float(r["eval_metrics/MASE[0.5]"]), float(r["eval_metrics/mean_weighted_sum_quantile_loss"]))
stop = int(sys.argv[3])
print(f"run: {sys.argv[1]} ({len(run)} configurations), stop {stop}k")
for label, name in REFS.items():
    ref = {}
    with open(f"{sys.argv[2]}/{name}") as f:
        for r in csv.DictReader(f):
            if int(r["stop_k"]) == stop:
                ref[r["config"]] = (float(r["mase"]), float(r["crps"]))
    common = sorted(set(run) & set(ref))
    for i, metric in enumerate(("MASE", "CRPS")):
        logs = {c: math.log(run[c][i] / ref[c][i]) for c in common}
        terms = {}
        for c, x in logs.items():
            terms.setdefault(c.rsplit("/", 1)[1], []).append(x)
        parts = ", ".join(f"{t} {math.exp(sum(v) / len(v)):.3f} ({sum(x < 0 for x in v)} of {len(v)} lower)"
                          for t, v in sorted(terms.items()))
        print(f"vs {label:17} {metric}: {len(common)} configurations, ratio {math.exp(sum(logs.values()) / len(logs)):.4f}, "
              f"run lower on {sum(x < 0 for x in logs.values())}; {parts}")
