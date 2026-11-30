"""The scores of dark green trained on the data of the Timestral composite run (#489), against
the two dark green trainings: GM-MASE and GM-CRPS at each stop.

A score is the geometric mean, over the 97 GIFT-Eval configurations, of the value of the run
divided by the value of the seasonal naive (gm_crps.py of #482). Lower is better.
  - The run and its cooldown: their result rows in the score folder (--ff, read only),
    heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv. A GM-MASE that is not the one of
    its score file (4 decimals) stops the script, and a stop with other than 97 configurations.
  - The two dark green trainings and the two cooldowns from 125k of seed 1:
    results/gm_crps.csv of #482.

The script prints a table of each metric, then the decision rule of issue comment 7258098867 of
#489, which was fixed before the first score. A metric is worse when its score is above its
threshold at each stop of a gate. The threshold is the mean of the two dark green trainings plus
the noise of one training (NOISE), at 4 decimals. The gate at 75k reads 50k and 75k. The gate at
166k reads the 6 stops from 50k on. The run stops at 75k, or gets no cooldown at 166k, only when
both metrics are worse. The script prints the verdict. A person decides.
Last, it prints the verdict of #482 on the whole training for each metric: "better" or "worse"
only when the score is beyond the noise on the same side at each of the 6 stops from 50k on,
else "no clear difference", with the stops beyond the noise on each side. Then the same rule on
the cooldown of the run against the 2 dark green cooldowns, at its 3 stops, with the noise of
one training and the gap to their mean at each stop.

Output: results/scores.csv (series, run, stop_k, gm_mase, gm_crps, configs).
Usage: python3 score_table.py [--ff <score folder>] [--out <report folder>]
"""
import argparse
import csv
import importlib.util
from decimal import ROUND_HALF_UP, Decimal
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
# The noise of one training (#482): the largest gap of the 2 dark green trainings from 50k on.
NOISE = {"gm_mase": 0.0189, "gm_crps": 0.0132}
# {gate: (its stops, the verdict when both metrics are worse, the other verdict)}
GATES = {75: ((50, 75), "stop the run", "continue to 166k"),
         166: ((50, 75, 100, 125, 150, 166), "no cooldown", "make the cooldown")}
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


def seeds(lines, metric):
    """The 2 dark green trainings, as {stop: value} each."""
    return [values(lines, f"Dark green, seed {i}", metric) for i in (1, 2)]


def threshold(lines, metric, k):
    """The mean of the 2 dark green scores at a stop plus the noise of one training, from 4
    decimals to 4 decimals: the thresholds of the issue comment."""
    return bound(seeds(lines, metric), metric, k, 1)


def above(lines, metric, stops):
    """{stop: (score at 4 decimals, threshold)} of the run at the stops, None with a stop that
    has no score."""
    run = values(lines, "Timestral data", metric)
    if not all(k in run for k in stops):
        return None
    return {k: (round(run[k], 4), threshold(lines, metric, k)) for k in stops}


def is_worse(lines, metric, stops):
    """True when the score is above its threshold at each stop. None with no decision yet."""
    found = above(lines, metric, stops)
    return None if found is None else all(score > limit for score, limit in found.values())


def floor(lines, metric, k):
    """The mean of the 2 dark green scores at a stop minus the noise of one training: the mirror
    of the threshold, with the same rounding."""
    return bound(seeds(lines, metric), metric, k, -1)


def bound(pair, metric, k, sign):
    """The mean of 2 reference scores at a stop (4 decimals) plus sign x the noise of one
    training, at 4 decimals."""
    one, two = (Decimal(f"{series[k]:.4f}") for series in pair)
    total = (one + two) / 2 + sign * Decimal(str(NOISE[metric]))
    return float(total.quantize(Decimal("0.0001"), ROUND_HALF_UP))


def verdict(run, pair, metric, stops):
    """(word, stops under the mean minus the noise, stops above the mean plus the noise) of a run
    against 2 references, or None when a stop has no score. The word is "better" or "worse" only
    when each stop is beyond the noise on the same side."""
    if not all(k in run for k in stops):
        return None
    low = [k for k in stops if round(run[k], 4) < bound(pair, metric, k, -1)]
    high = [k for k in stops if round(run[k], 4) > bound(pair, metric, k, 1)]
    word = ("better" if len(low) == len(stops) else "worse" if len(high) == len(stops)
            else "no clear difference")
    return word, low, high


def verdict_482(lines, metric):
    """The verdict of #482 on the whole training, over the 6 stops from 50k on."""
    run = values(lines, "Timestral data", metric)
    return verdict(run, seeds(lines, metric), metric, GATES[166][0])


def cooldowns(lines, metric):
    """The cooldown of the run and the 2 dark green cooldowns, as {stop: value} each."""
    return (values(lines, "Timestral data, cooldown", metric),
            [values(lines, f"Dark green, cooldown {i}", metric) for i in (1, 2)])


def verdict_cooldown(lines, metric):
    """The same rule on the cooldown of the run against the 2 dark green cooldowns, over the 3
    stops of the cooldown, with the noise of one training."""
    run, pair = cooldowns(lines, metric)
    return verdict(run, pair, metric, RUNS[1][2])


def decision(lines, gate):
    """The verdict of a gate, or None when a stop of the gate has no score."""
    stops, both_worse, other = GATES[gate]
    worse = [is_worse(lines, metric, stops) for metric, _ in METRICS]
    return None if None in worse else both_worse if all(worse) else other


def comparison(lines, metric):
    """One row for each scored stop of the run: its value, the 2 dark green trainings, the gap to
    their mean, and its side of the 2 trainings."""
    run, (one, two) = values(lines, "Timestral data", metric), seeds(lines, metric)
    out = []
    for k, v in sorted(run.items()):
        low, high = min(one[k], two[k]), max(one[k], two[k])
        side = "above both" if v > high else "below both" if v < low else "between"
        out.append(dict(stop_k=k, run=v, seed_1=one[k], seed_2=two[k],
                        gap=v - (one[k] + two[k]) / 2, side=side))
    return out


def print_comparison(lines, metric, name):
    print(f"\n{name}, noise of one training {NOISE[metric]}")
    print("| Stop | Timestral data | Dark green, seed 1 | Dark green, seed 2 | Gap to their mean | "
          "Threshold (mean + noise) | Side of the 2 seeds |\n|---|---|---|---|---|---|---|")
    for r in comparison(lines, metric):
        print(f"| {r['stop_k']}k | {r['run']:.4f} | {r['seed_1']:.4f} | {r['seed_2']:.4f} | "
              f"{r['gap']:+.4f} | {threshold(lines, metric, r['stop_k']):.4f} | {r['side']} |")
    for series in ("Timestral data, cooldown", "Dark green, cooldown 1",
                   "Dark green, cooldown 2"):
        points = values(lines, series, metric)
        if points:
            print(f"{series}: " + ", ".join(f"{k}k {v:.4f}" for k, v in sorted(points.items())))


def print_rule(lines):
    """The verdict of each gate, then the plain reading for information."""
    for gate, (stops, _, _) in GATES.items():
        print(f"\nRule at {gate}k: {decision(lines, gate) or 'no decision yet'}")
        for metric, name in METRICS:
            found = above(lines, metric, stops)
            if found is None:
                print(f"{name}: a stop of {', '.join(f'{k}k' for k in stops)} has no score")
                continue
            worse = "worse" if is_worse(lines, metric, stops) else "not worse"
            print(f"{name}: {worse} (" + ", ".join(
                f"{k}k {score:.4f} {'above' if score > limit else 'at or under'} {limit:.4f}"
                for k, (score, limit) in found.items()) + ")")
    sides = [r["side"] for metric, _ in METRICS for r in comparison(lines, metric)]
    print(f"\nInformation only: {sides.count('above both')} of {len(sides)} scores are above both "
          "dark green seeds (all the stops, with no margin)")
    print_verdict(lines)


def print_verdict(lines):
    """The verdict of #482 for each metric, with the stops beyond the noise on each side."""
    print("\nVerdict of #482 (a gap to the mean of the 2 dark green trainings beyond the noise of "
          "one training, on the same side, at each stop from 50k on)")
    for metric, name in METRICS:
        found = verdict_482(lines, metric)
        print(f"{name}: " + ("a stop from 50k on has no score" if found is None
                             else verdict_words(found, 6)))
    print_cooldown(lines)


def print_cooldown(lines):
    """The same rule on the cooldown, with the gap to the mean of the 2 dark green cooldowns."""
    print("\nVerdict of the cooldown with the same rule (a gap to the mean of the 2 dark green "
          "cooldowns beyond the noise of one training, on the same side, at each of the 3 stops "
          "of the cooldown)")
    for metric, name in METRICS:
        found = verdict_cooldown(lines, metric)
        if found is None:
            print(f"{name}: a stop of the cooldown has no score")
            continue
        run, (one, two) = cooldowns(lines, metric)
        gaps = ", ".join(f"{k}k {run[k] - (one[k] + two[k]) / 2:+.4f}" for k in sorted(run))
        print(f"{name}: {verdict_words(found, 3)}. Gaps to their mean: {gaps}")


def verdict_words(found, count):
    """'<word>. Under the mean minus the noise at ...' of a verdict over <count> stops."""
    word, low, high = found
    return (f"{word}. Under the mean minus the noise at {len(low)} of {count} stops "
            f"({stop_names(low)}), above the mean plus the noise at {len(high)} of {count} "
            f"({stop_names(high)})")


def stop_names(stops):
    """The stops as '75k, 100k', or 'no stop'."""
    return ", ".join(f"{k}k" for k in stops) or "no stop"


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
    print_rule(lines)


if __name__ == "__main__":
    main()
