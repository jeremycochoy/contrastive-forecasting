"""The verdict of each ablation row (#482): its gap to the reference against the noise of one training.

The gap of a row at a stop: the row minus the mean of the two reference trainings (the
reference, seed 1, and the second training, seed 2), or minus seed 1 alone at a stop that
seed 2 has not scored. The gap range of a row covers its stops from 50k on.

The noise of a metric: the largest absolute gap between the two reference trainings at the
same stop (the full-training gap), over the stops from 50k on that both have (the same stops
as the gaps). It is the largest, not the median: the rule is the stricter one.

A row is "worse" when its smallest gap from 50k on is above the noise, "better" when its
largest gap from 50k on is below minus the noise, and "no clear difference" otherwise.
"No clear difference" is not "no effect": the table also gives the mean gap from 50k on and
the number of stops at which the row is above the reference. A row with no 166k score yet
gets the verdict "partial", with no effect stated. The start at 50k is fixed. The column
verdict_all_stops gives the verdict of the same rule over all the stops (from 10k on), and the
script prints each row whose verdict differs. GM-MASE and GM-CRPS each have their own noise
and verdict.

Inputs: results/ablation_gm_mase.csv (plot_ablations.py) and results/ablation_gm_crps.csv
(plot_ablations.py --metric crps). Output: results/verdict_table.csv.
Usage: python3 verdict_table.py [--out <report folder>]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROM_STOP = 50  # the stops from which a gap counts
METRICS = [("gm_mase", "ablation_gm_mase.csv"), ("gm_crps", "ablation_gm_crps.csv")]


def load_labels():
    """The figure labels in plain text (gm_crps.plain: no TeX)."""
    def load(name):
        spec = importlib.util.spec_from_file_location(f"{name}_482", HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    plain = load("gm_crps").plain
    return {row: plain(label) for row, label in load("plot_ablations").LABELS.items()}


def number(text):
    return float(text) if text else None


def read(path, key):
    """One dict per row and stop: row, stop_k, value, reference, reference_seed2."""
    with open(path) as f:
        return [dict(row=int(r["row"]), stop_k=int(r["stop_k"]), value=number(r[key]),
                     ref=number(r["reference"]), ref2=number(r["reference_seed2"]))
                for r in csv.DictReader(f)]


def noise(lines, start=FROM_STOP):
    """(largest |reference - second reference| at a stop from ``start`` on, those stops)."""
    gaps = {l["stop_k"]: abs(l["ref"] - l["ref2"]) for l in lines
            if l["ref"] is not None and l["ref2"] is not None and l["stop_k"] >= start}
    return (max(gaps.values()), sorted(gaps)) if gaps else (None, [])


def gap(line):
    """The row minus the mean of the two references (or the first one alone)."""
    base = line["ref"] if line["ref2"] is None else (line["ref"] + line["ref2"]) / 2
    return line["value"] - base


def verdict(gaps, level, final):
    """worse / better / no clear difference, from the gaps at the stops and the noise. A row
    with no 166k score yet gives "partial" only: its gaps are in the other columns."""
    if not gaps or level is None:
        return "not scored yet"
    if min(gaps) > level:
        word = "worse"
    elif max(gaps) < -level:
        word = "better"
    else:
        word = "no clear difference"
    return word if final else "partial"


def signed(value):
    """A gap with its sign and 4 decimals, with no sign for a gap that rounds to 0."""
    text = f"{value:+.4f}"
    return "0.0000" if text in ("+0.0000", "-0.0000") else text


def rows_of(lines, level, stops, labels):
    out, all_level = [], noise(lines, start=0)[0]
    for row in sorted({l["row"] for l in lines}):
        mine = [l for l in lines if l["row"] == row and l["value"] is not None]
        late = [(l["stop_k"], gap(l)) for l in mine if l["stop_k"] >= FROM_STOP]
        last = next((l for l in mine if l["stop_k"] == 166), None)
        gaps = [g for _, g in late]
        above = sum(gap(l) > 0 for l in mine)  # all its stops: the row is above the reference
        out.append(dict(row=row, name=labels[row], at_166k="" if last is None else f"{last['value']:.4f}",
                        gap_166k="" if last is None else signed(gap(last)),
                        gap_mean=signed(sum(gaps) / len(gaps)) if gaps else "",
                        gap_min=signed(min(gaps)) if gaps else "", gap_max=signed(max(gaps)) if gaps else "",
                        stops_above=f"{above} of {len(mine)}" if mine else "",
                        stops=" ".join(f"{k}k" for k, _ in late), noise="" if level is None else f"{level:.4f}",
                        noise_stops=" ".join(f"{k}k" for k in stops),
                        verdict=verdict(gaps, level, last is not None),
                        verdict_all_stops=verdict([gap(l) for l in mine], all_level, last is not None)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    labels, table = load_labels(), []
    for key, name in METRICS:
        lines = read(a.out / "results" / name, key)
        level, stops = noise(lines)
        for r in rows_of(lines, level, stops, labels):
            table.append(dict(metric=key, **r))
    path = a.out / "results" / "verdict_table.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for m, _ in METRICS:
        n = [r["noise"] for r in table if r["metric"] == m][0]
        print(f"{m}: noise {n} ({[r['noise_stops'] for r in table if r['metric'] == m][0]}); "
              f"verdicts {sorted({r['verdict'] for r in table if r['metric'] == m})}")
        for r in table:
            if r["metric"] == m and r["verdict"] != r["verdict_all_stops"]:
                print(f"  {r['name']}: {r['verdict']} from 50k on, {r['verdict_all_stops']} over all its stops")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
