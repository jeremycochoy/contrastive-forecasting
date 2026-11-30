"""The noise of one training with each head (#486, step 4), by the rule of #482.

The noise of a metric: the largest absolute gap between the two reference
trainings (seed 1 and seed 2) at the same stop, over the stops from 50k on
that both have. The function is noise() of verdict_table.py of #482, so both
heads get the same code:
  - the new head: results/step4_scores.csv (collect_step4.py)
  - the attention head: results/gm_crps.csv of #482
The script stops with an error when the noise of the attention head is not
the noise of results/verdict_table.csv of #482 (4 decimals).

Output: results/step4_noise.csv, one line for each head and metric: head,
metric, noise (4 decimals, as in #482), stop_k (the stop of the largest gap),
stops (the stops of the rule).

Usage:  python3 step4_noise.py [--out <report folder>]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
ABLATIONS = REPO / "reports" / "2026-11-27_paper_ablations"
SEED1, SEED2 = "Reference, seed 1", "Reference, seed 2"
METRICS = ["gm_mase", "gm_crps"]


def verdict_table():
    """verdict_table.py of #482, the module of noise()."""
    path = ABLATIONS / "scripts" / "verdict_table.py"
    spec = importlib.util.spec_from_file_location("verdict_table_482", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def references(path, metric):
    """The lines of noise(): stop_k, ref (seed 1) and ref2 (seed 2) at each
    stop of a table with the columns series, stop_k and the metric."""
    values = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["series"] in (SEED1, SEED2):
                values.setdefault(int(r["stop_k"]), {})[r["series"]] = float(r[metric])
    return [{"stop_k": k, "ref": v.get(SEED1), "ref2": v.get(SEED2)}
            for k, v in sorted(values.items())]


def noise_line(head, metric, lines, noise):
    """One line of step4_noise.csv, or None when the two references have no
    common stop from 50k on."""
    level, stops = noise(lines)
    if level is None:
        return None
    at = next(l["stop_k"] for l in lines if l["stop_k"] in stops
              and abs(l["ref"] - l["ref2"]) == level)
    return {"head": head, "metric": metric, "noise": f"{level:.4f}",
            "stop_k": at, "stops": " ".join(f"{k}k" for k in stops)}


def noise_of_482():
    """{metric: noise} of results/verdict_table.csv of #482."""
    with open(ABLATIONS / "results" / "verdict_table.csv") as f:
        return {r["metric"]: r["noise"] for r in csv.DictReader(f)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    noise, old = verdict_table().noise, noise_of_482()
    tables = [("new head", a.out / "results" / "step4_scores.csv"),
              ("attention head", ABLATIONS / "results" / "gm_crps.csv")]
    out = [line for head, path in tables for metric in METRICS
           if (line := noise_line(head, metric, references(path, metric), noise))]
    for line in out:
        if line["head"] == "attention head" and line["noise"] != old[line["metric"]]:
            raise SystemExit(f"attention head, {line['metric']}: noise "
                             f"{line['noise']}, #482 has {old[line['metric']]}")
    path = a.out / "results" / "step4_noise.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, ["head", "metric", "noise", "stop_k", "stops"])
        writer.writeheader()
        writer.writerows(out)
    for line in out:
        print(f"{line['head']}, {line['metric']}: {line['noise']} at "
              f"{line['stop_k']}k ({line['stops']})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
