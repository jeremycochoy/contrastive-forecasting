"""The scores of dark green trained on the data of the Timestral composite run (#489), against
the two dark green trainings: GM-MASE and GM-CRPS at each stop.

A score is the geometric mean, over the 97 GIFT-Eval configurations, of the value of the run
divided by the value of the seasonal naive (gm_crps.py of #482). Lower is better.
  - The run and its cooldown: their result rows in the score folder (--ff, read only),
    heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv. A GM-MASE that is not the one of
    its score file (4 decimals) stops the script, and a stop with other than 97 configurations.
  - The two dark green trainings and the two cooldowns from 125k of seed 1:
    results/gm_crps.csv of #482.

Output: results/scores.csv (series, run, stop_k, gm_mase, gm_crps, configs). The script prints a
table of each metric: the run, the two trainings, and the gap of the run to their mean.
Usage: python3 score_table.py [--ff <score folder>] [--out <report folder>]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABLATIONS = HERE.parents[1] / "2026-11-27_paper_ablations"
FF = "/home/jupyter/cf_runs/cf-489/ff"
RUN = "g166b_w320e6f6_timestral_mix"
# {series of results/gm_crps.csv of #482: series here}. The 2 cooldowns start from the 125k save
# of seed 1, and the second one has another data seed (#425).
DARK_GREEN = {"Reference, seed 1": "Dark green, seed 1",
              "Reference, seed 2": "Dark green, seed 2",
              "Reference cooldown cd125to1em6": "Dark green, cooldown 1",
              "Reference cooldown cd125to1em6_seed2": "Dark green, cooldown 2"}
# (series, run, stops in thousands of steps)
RUNS = [("Timestral data", RUN, (10, 25, 50, 75, 100, 125, 150, 166)),
        ("Timestral data, cooldown", RUN + "_cd125to1em6", (140, 150, 166))]
METRICS = [("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS")]
FROM_STOP = 50          # the noise of one training reads the stops from 50k on (#482)
CONFIGS = 97


def load_gm():
    """gm_crps.py of #482: the geometric means."""
    spec = importlib.util.spec_from_file_location(
        "gm_crps_482", ABLATIONS / "scripts" / "gm_crps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GM = load_gm()


def dark_green_lines():
    """The lines of the dark green trainings and of their cooldowns."""
    with open(ABLATIONS / "results" / "gm_crps.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["series"] in DARK_GREEN]
    return [dict(series=DARK_GREEN[r["series"]], run=r["run"], stop_k=int(r["stop_k"]),
                 gm_mase=float(r["gm_mase"]), gm_crps=float(r["gm_crps"]),
                 configs=int(r["configs"])) for r in rows]


def check(ff, tag, line):
    """Stop on a stop that is not complete, or that has another score in its score file."""
    if line["configs"] != CONFIGS:
        raise SystemExit(f"{tag}: {line['configs']} configurations, not {CONFIGS}")
    path = Path(ff) / "results" / f"score_{tag}.txt"
    score = float(path.read_text().split()[0])
    if abs(round(line["gm_mase"], 4) - score) > 1e-9:
        raise SystemExit(f"{tag}: GM-MASE {line['gm_mase']:.4f} of the rows, "
                         f"{score:.4f} in {path.name} ({line['stop_k']}k)")


def run_lines(ff):
    """The lines of the run and of its cooldown, for the stops with a score file."""
    out = []
    for series, run, stops in RUNS:
        for k in stops:
            tag = f"{run}_bb{k}k_h30k_control"
            path = Path(ff) / "heads" / "eval" / tag / "gift" / "all_results.csv"
            if not (path.is_file() and (Path(ff) / "results" / f"score_{tag}.txt").is_file()):
                continue
            rows = GM.read(path)
            mase, configs = GM.gm_relative(rows, GM.naive_rows(), GM.MASE)
            crps, _ = GM.gm_relative(rows, GM.naive_rows(), GM.CRPS)
            line = dict(series=series, run=run, stop_k=k, gm_mase=round(mase, 6),
                        gm_crps=round(crps, 6), configs=configs)
            check(ff, tag, line)
            out.append(line)
    return out


def table(ff):
    """The lines of each series and stop with a score."""
    return dark_green_lines() + run_lines(ff)


def values(lines, series, metric):
    """{stop: value} of a series."""
    return {line["stop_k"]: line[metric] for line in lines if line["series"] == series}


def noise(lines, metric):
    """The noise of one training: the largest gap of the 2 dark green trainings at a stop, from
    50k on (verdict_table.py of #482)."""
    one, two = (values(lines, f"Dark green, seed {i}", metric) for i in (1, 2))
    return max(abs(one[k] - two[k]) for k in one if k in two and k >= FROM_STOP)


def comparison(lines, metric):
    """One row for each scored stop of the run: its value, the 2 dark green trainings, the gap to
    their mean, and if the run is above both (worse) or below both (better)."""
    run = values(lines, "Timestral data", metric)
    one, two = (values(lines, f"Dark green, seed {i}", metric) for i in (1, 2))
    return [dict(stop_k=k, run=v, seed_1=one[k], seed_2=two[k], gap=v - (one[k] + two[k]) / 2,
                 above_both=v > max(one[k], two[k]), below_both=v < min(one[k], two[k]))
            for k, v in sorted(run.items()) if k in one and k in two]


def print_comparison(lines, metric, name):
    print(f"\n{name}: noise of one training {noise(lines, metric):.4f}")
    print(f"| Stop | Timestral data | Dark green, seed 1 | Dark green, seed 2 | "
          f"Gap to their mean | Against both |\n|---|---|---|---|---|---|")
    for r in comparison(lines, metric):
        side = "worse" if r["above_both"] else "better" if r["below_both"] else "between"
        print(f"| {r['stop_k']}k | {r['run']:.4f} | {r['seed_1']:.4f} | {r['seed_2']:.4f} | "
              f"{r['gap']:+.4f} | {side} |")
    for series in ("Timestral data, cooldown", "Dark green, cooldown 1",
                   "Dark green, cooldown 2"):
        points = values(lines, series, metric)
        if points:
            print(f"{series}: " + ", ".join(f"{k}k {v:.4f}" for k, v in sorted(points.items())))


def write_csv(lines, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ff", default=FF, help="the score folder of the run")
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    a = p.parse_args(argv)
    lines = table(a.ff)
    write_csv(lines, a.out / "results" / "scores.csv")
    print(f"wrote {a.out / 'results' / 'scores.csv'}: {len(lines)} lines")
    for metric, name in METRICS:
        print_comparison(lines, metric, name)


if __name__ == "__main__":
    main()
