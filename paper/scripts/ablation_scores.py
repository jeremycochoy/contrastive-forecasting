"""The scores of the ablation runs of this version (contrastive-forecasting#513), at each stop.

For each run and stop (10k, 20k, 40k, 80k), with a context of 32,768 values: the GM-MASE and the
GM-CRPS over the 97 GIFT-Eval configurations and over each term (short, medium, long), against
paper/data/gift_eval/seasonal_naive.csv. For the bootstrap of plot_ablation.py: the sum of
log(score / seasonal naive) over the configurations of each dataset (the 6 M4 sets are one
dataset, as in the first version). Each GM is checked against the score file that the run wrote
on elisa (4 decimals). A mismatch stops the script.

Input: a local copy of these files of /home/jupyter/cf_runs/cf-513 on elisa (scp, read only):
  <run>/eval/<k>k/ts_<code>/gift_eval_results/all_results.csv
  <run>/results_box/score_<run>_<k>k_ts_<code>.txt (or score_<run>_r2_<k>k_..., scored after a resume)
Outputs: paper/data/ablation/scores_by_step.csv and paper/data/ablation/log_sums.csv.
Usage: python3 paper/scripts/ablation_scores.py <folder of the copy>
"""
import csv
import math
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
NAIVE = PAPER / "data" / "gift_eval" / "seasonal_naive.csv"
OUT = PAPER / "data" / "ablation"
STOPS = [10, 20, 40, 80]
TERMS = ["short", "medium", "long"]
COLUMNS = {"mase": "eval_metrics/MASE[0.5]", "crps": "eval_metrics/mean_weighted_sum_quantile_loss"}

REF = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
CREF = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
# (table, key, part, label, run, code). The order and the labels are those of the tables of the
# paper. The code is the version of the training code (dropout: its own kernel, GRU: its fix).
RUNS = [
    ("align", "ref", "", "Reference, seed 1", REF, "f2c21236"),
    ("align", "ref_seed2", "", "Reference, seed 2", REF + "_ab00_seed2", "f2c21236"),
    ("align", "noarma", "Data", "No forked ARMA series", REF + "_ab01_noarma", "f2c21236"),
    ("align", "nocrossfade", "Data", "No crossfade series", REF + "_ab02_nocrossfade", "f2c21236"),
    ("align", "nomixup", "Data", "No mixup", REF + "_ab03_nomixup", "f2c21236"),
    ("align", "ewma", "Input", "EWMA normalisation", REF + "_ab04_ewma", "f2c21236"),
    ("align", "gru", "Input", "GRU patch embedding", REF + "_ab06_gru", "3f352926"),
    ("align", "nosphere", "Model", "No sphere",
     "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k", "e2c14843"),
    ("align", "noconv", "Model", "No convolution", REF + "_ab08_noconv", "f2c21236"),
    ("align", "dropkey", "Model", "DropKey, $p = 0.1$", REF + "_ab09_dropkey01", "f2c21236"),
    ("align", "dropout", "Model", "Dropout of $0.1$", REF + "_ab10_dropout01", "df669ea0"),
    ("align", "noema", "Loss", "Student targets", REF + "_ab11_noema", "f2c21236"),
    ("align", "emaconst", "Loss", "Constant EMA momentum", REF + "_ab18_emaconst", "f2c21236"),
    ("align", "nosigrege", "Loss", "No SIGReg on $e$", REF + "_ab12_nosigrege", "f2c21236"),
    ("align", "nosigregh", "Loss", "No SIGReg on $h$", REF + "_ab13_nosigregh", "f2c21236"),
    ("align", "norep", "Loss", r"No $\mathcal{L}_{\mathrm{rep}}$",
     "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "f2c21236"),
    ("align", "noema_norep", "Loss", r"No EMA teacher, no $\mathcal{L}_{\mathrm{rep}}$",
     REF + "_ab16_noema_norep", "f2c21236"),
    ("align", "nosigreg", "Loss", "No SIGReg", REF + "_ab17_nosigreg", "f2c21236"),
    ("contrastive", "cref", "", "Reference", CREF, "f2c21236"),
    ("contrastive", "c_norep", "Loss", "No representation positive",
     "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "f2c21236"),
    ("contrastive", "c_matched", "Loss", "Matched negatives, no representation positive",
     "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
     "f2c21236"),
    ("contrastive", "c_nosphere", "Model", "No sphere", CREF + "_abC4_nosphere", "f2c21236"),
    ("contrastive", "c_noema", "Loss", "Student targets", CREF + "_abC5_noema", "f2c21236"),
    ("contrastive", "c_emaconst", "Loss", "Constant EMA momentum", CREF + "_abC7_emaconst", "f2c21236"),
    ("contrastive", "c_nosigreg", "Loss", "No SIGReg", CREF + "_abC6_nosigreg", "f2c21236"),
]


def dataset(config):
    name = config.split("/")[0]
    return "m4" if name.startswith("m4_") else name


def read(path):
    with open(path) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def gm(logs):
    return math.exp(sum(logs) / len(logs))


def score_file(path):
    """{name: value} of a score file: gm_mase, gm_crps and <metric>_<term>."""
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("GM-MASE (97"):
            out["gm_mase"] = float(line.split(":")[1])
        elif line.startswith("GM-CRPS (97"):
            out["gm_crps"] = float(line.split(":")[1])
        elif line.split(" ")[0] in TERMS:
            term = line.split(" ")[0]
            parts = line.split(":")[1].replace(",", " ").split()
            out[f"mase_{term}"], out[f"crps_{term}"] = float(parts[1]), float(parts[3])
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    copy = Path(sys.argv[1])
    naive = read(NAIVE)
    names = sorted({dataset(c) for c in naive})
    scores, sums, missing = [], [], []
    for table, key, part, label, run, code in RUNS:
        for k in STOPS:
            path = copy / run / "eval" / f"{k}k" / f"ts_{code}" / "gift_eval_results" / "all_results.csv"
            if not path.is_file():
                missing.append(f"{key} {k}k")
                continue
            results = read(path)
            if set(results) != set(naive):
                sys.exit(f"{path}: {len(results)} configurations, the seasonal naive has {len(naive)}")
            logs = {m: {c: math.log(float(results[c][col]) / float(naive[c][col])) for c in naive}
                    for m, col in COLUMNS.items()}
            line = dict(table=table, key=key, part=part, label=label, run=run, code=code, stop_k=k)
            for m in COLUMNS:
                line[f"gm_{m}"] = gm(list(logs[m].values()))
            for m in COLUMNS:
                for term in TERMS:
                    line[f"{m}_{term}"] = gm([v for c, v in logs[m].items() if c.split("/")[-1] == term])
            # A run scored again after a resume has "_r<N>" before the stop (_r2, and up to _r8 for the
            # GRU run). The highest N is the newest file. With no resume, the name has no suffix.
            box = copy / run / "results_box"
            plain = box / f"score_{run}_{k}k_ts_{code}.txt"
            resumed = {int(m.group(1)): p for p in box.glob(f"score_{run}_r*_{k}k_ts_{code}.txt")
                       if (m := re.fullmatch(rf"score_{re.escape(run)}_r(\d+)_{k}k_ts_{code}\.txt", p.name))}
            check = resumed[max(resumed)] if resumed else plain
            if not check.is_file():
                sys.exit(f"no score file {plain}")
            for name, value in score_file(check).items():
                if abs(line[name] - value) > 6e-5:
                    sys.exit(f"{key} {k}k {name}: {line[name]:.5f} here, {value} in {check.name}")
            scores.append(line)
            for m in COLUMNS:
                for name in names:
                    configs = [c for c in naive if dataset(c) == name]
                    sums.append(dict(key=key, stop_k=k, metric=m, dataset=name, configs=len(configs),
                                     log_sum=f"{sum(logs[m][c] for c in configs):.9f}"))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scores_by_step.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in s.items()} for s in scores)
    with open(OUT / "log_sums.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sums[0]))
        writer.writeheader()
        writer.writerows(sums)
    print(f"{len(scores)} run stops, each checked against its score file; {len(names)} datasets")
    print("not scored yet:", ", ".join(missing) if missing else "none")


if __name__ == "__main__":
    main()
