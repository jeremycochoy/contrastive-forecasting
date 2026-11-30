"""GM-Relative CRPS and GM-Relative MASE of each run at each stop (#482), from the
per-configuration GIFT-Eval results.

For each run and stop: the geometric mean over the 97 GIFT-Eval configurations of the
value of the run divided by the value of the seasonal naive, as on the GIFT-Eval
leaderboard. CRPS is the column ``eval_metrics/mean_weighted_sum_quantile_loss`` (the
CRPS of the leaderboard), MASE is ``eval_metrics/MASE[0.5]``.

The runs (read only):
  - the 18 runs of this report (scripts/make_runs.py: the rows and SEED2):
    cf-482/ff/heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv
  - the reference and its 3 cooldowns of #425: hp64/ff/heads/eval/<run>_bb<k>k_h30k_control/...
  - the two Moirai copies of the paper (paper/data/gm_curves/README.md), value space:
    width 64, reports/2026-11-14_moirai_width64/results/per_config/cf462_mpe_w64_native<k>k.csv
    width 384, reports/2026-09-06_moirai_small_size/results/per_config/radar/moirai421ew_native<k>k.csv
The seasonal naive: paper/data/gift_eval/seasonal_naive.csv.

Check: the GM-Relative MASE from these files, at 4 decimals, must equal the score file of
the run and stop where one exists. The script prints the largest difference. The results
file holds 6 decimals, so the derived numbers (gaps, noise, counts) do not depend on the
rounding.

Outputs: results/gm_crps.csv (series, run, stop_k, gm_crps, gm_mase, configs), and for the
paper paper/data/gm_curves/gm_crps_by_step.csv: the GM-Relative CRPS of each line of
gm_mase_by_step.csv (the same width, series and stop). The GM-MASE of those files must equal
gm_mase_by_step.csv. The script prints the largest difference.
Usage: python3 gm_crps.py [--out <report folder>] [--paper-out <folder>]
"""
import argparse
import csv
import functools
import importlib.util
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
CF482 = Path("/home/jupyter/cf_runs/cf-482/ff")
HP64 = Path("/home/jupyter/cf_runs/hp64/ff")
SEASONAL_NAIVE = REPO / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
CRPS, MASE = "eval_metrics/mean_weighted_sum_quantile_loss", "eval_metrics/MASE[0.5]"
STOPS = [10, 25, 50, 75, 100, 125, 140, 150, 166]
MOIRAI = [("Moirai copy, width 64", "cf462_mpe_w64",
           REPO / "reports/2026-11-14_moirai_width64/results/per_config/cf462_mpe_w64_native{k}k.csv"),
          ("Moirai copy, width 384", "cf421ew_moirai_k3",
           REPO / "reports/2026-09-06_moirai_small_size/results/per_config/radar/moirai421ew_native{k}k.csv")]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_482", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    """{configuration: row} of an all_results CSV."""
    with open(path) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


def gm_relative(results, naive, column):
    """(geometric mean of the run over the seasonal naive, configurations used)."""
    logs = [math.log(float(r[column]) / float(naive[c][column]))
            for c, r in results.items() if c in naive]
    return (math.exp(sum(logs) / len(logs)), len(logs)) if logs else (None, 0)


@functools.lru_cache(maxsize=None)
def naive_rows():
    return read(SEASONAL_NAIVE)


@functools.lru_cache(maxsize=None)
def raw_gm_mase(ff, run, k):
    """The unrounded GM-Relative MASE of a run at a stop, from its result rows in the score
    folder ``ff``, or None with no result file."""
    path = Path(ff) / "heads" / "eval" / f"{run}_bb{k}k_h30k_control" / "gift" / "all_results.csv"
    return gm_relative(read(path), naive_rows(), MASE)[0] if path.is_file() else None


def plain(label):
    """A label of plot_ablations.py with no TeX: "No $\\mathcal{L}_{\\mathrm{rep}}$" -> "No L_rep"."""
    for tex, text in ((r"$\mathcal{L}_{\mathrm{rep}}$", "L_rep"),
                      (r"$\mathcal{L}_{\mathrm{align}}$", "L_align"), ("$e$", "e"), ("$h$", "h")):
        label = label.replace(tex, text)
    return label


def follower_series(runs):
    """(series, run, {stop: all_results path}, score folder) of the runs scored by the
    follower: the 18 runs of this report, the reference and its cooldowns."""
    out, labels = [], load_script("plot_ablations").LABELS
    for row in [runs.SEED2] + runs.ROWS:
        name = runs.run_name(row[0], row[1])
        out.append((plain(labels[row[0]]) if row[0] else "Reference, seed 2", name, CF482))
    out.append(("Reference, seed 1", runs.REF, HP64))
    for suffix in ("_cd100to1em6", "_cd125to1em6", "_cd125to1em6_seed2"):
        out.append((f"Reference cooldown {suffix[1:]}", runs.REF + suffix, HP64))
    out.append(("Joint loss, tau 0.3 (6+6, width 320)", TAU03, HP64))
    return [(series, run, {k: ff / "heads" / "eval" / f"{run}_bb{k}k_h30k_control" / "gift"
                           / "all_results.csv" for k in STOPS}, ff) for series, run, ff in out]


def table(naive):
    """One dict per series, run and stop with a results file, and the largest gap between
    the GM-MASE of the file and the score file of the follower."""
    runs, lines, worst = load_script("make_runs"), [], 0.0
    sources = follower_series(runs) + [
        (series, run, {k: Path(str(pattern).format(k=k)) for k in STOPS}, None)
        for series, run, pattern in MOIRAI]
    for series, run, paths, ff in sources:
        for k, path in paths.items():
            if not path.is_file():
                continue
            results = read(path)
            crps, n = gm_relative(results, naive, CRPS)
            mase, _ = gm_relative(results, naive, MASE)
            lines.append(dict(series=series, run=run, stop_k=k, gm_crps=round(crps, 6),
                              gm_mase=round(mase, 6), configs=n))
            score = ff and ff / "results" / f"score_{run}_bb{k}k_h30k_control.txt"
            if score and score.is_file():
                worst = max(worst, abs(round(mase, 4) - float(score.read_text().split()[0])))
    return lines, worst


# The joint loss on the teacher at tau 0.3 (6+6 layers, width 320), of #425
TAU03 = "g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k"
GREEN64 = "g166b_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix"
GREEN384 = "g166b_w384e1f5_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix"
EVAL = str(HP64 / "heads" / "eval" / "{run}_bb{k}k_h30k_control" / "gift" / "all_results.csv")
# The series of paper/data/gm_curves/gm_mase_by_step.csv: (width, series) -> results file
PAPER_SERIES = {("64", "ours"): EVAL.replace("{run}", GREEN64),
                ("64", "ours_cooldown"): EVAL.replace("{run}", GREEN64 + "_cd135"),
                ("64", "moirai_style"): str(MOIRAI[0][2]),
                ("384", "ours"): EVAL.replace("{run}", GREEN384),
                ("384", "ours_cooldown"): EVAL.replace("{run}", GREEN384 + "_cd125"),
                ("384", "moirai_style"): str(MOIRAI[1][2])}
PAPER_CURVES = REPO / "paper" / "data" / "gm_curves"


def paper_curves(naive):
    """The GM-CRPS of each line of gm_mase_by_step.csv of the paper, and the largest gap
    between its GM-MASE and the GM-MASE of the files."""
    with open(PAPER_CURVES / "gm_mase_by_step.csv") as f:
        rows = list(csv.DictReader(f))
    out, worst = [], 0.0
    for row in rows:
        path = Path(PAPER_SERIES[(row["width"], row["series"])].format(k=row["step_k"]))
        results = read(path)
        crps, _ = gm_relative(results, naive, CRPS)
        mase, _ = gm_relative(results, naive, MASE)
        worst = max(worst, abs(round(mase, 4) - float(row["gm_mase"])))
        out.append(dict(width=row["width"], series=row["series"], step_k=row["step_k"],
                        gm_crps=f"{crps:.4f}"))
    return out, worst


def write_csv(lines, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--paper-out", type=Path, default=PAPER_CURVES)
    a = p.parse_args(argv)
    naive = read(SEASONAL_NAIVE)
    curves, gap = paper_curves(naive)
    write_csv(curves, a.paper_out / "gm_crps_by_step.csv")
    print(f"paper curves: {len(curves)} lines, largest |GM-MASE of the files - "
          f"gm_mase_by_step.csv| {gap:.4f}; wrote {a.paper_out / 'gm_crps_by_step.csv'}")
    lines, worst = table(naive)
    path = a.out / "results" / "gm_crps.csv"
    write_csv(lines, path)
    print(f"{len(lines)} run stops, largest |GM-MASE of the files - score file| {worst:.4f}; "
          f"configurations per stop {sorted({line['configs'] for line in lines})}; wrote {path}")


if __name__ == "__main__":
    main()
