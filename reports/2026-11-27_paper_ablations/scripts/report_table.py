"""The two tables of paper_ablations.md (#482): replaces the tables of the report.

The first table, from results/verdict_table.csv (verdict_table.py): the change, the GM-MASE at 166k
steps, its gap (the score minus the mean of the two references) at 166k, its mean gap from 50k on,
its scored steps above this mean, its verdict with the noise, and the value, gap and verdict of the
GM-CRPS. A row with no 166k score gives "not scored yet".
The second table, from results/best_checkpoint.csv (best_checkpoint.py): for each run and metric,
the score at its best checkpoint, its gap and its certainty there, and its certainty at 166k steps.
Two labels state what the row changes besides its name (notes on the rows in EXECUTION_LOG.md).

Usage: python3 report_table.py [--report <paper_ablations.md>] [--table <verdict_table.csv>]
           [--best <best_checkpoint.csv>] [--check]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADS = ("| Change | GM-MASE at 166k steps |", "| Run | Best checkpoint (steps) |")
EXTRA = {"Instance normalization":
         "Instance normalization (the losses use only the anchors whose next patch follows the context, and "
         "the head target is the last 15 % to 50 % of the window, as in uni2ts)",
         "L_align at distance 1": "L_align at distance 1 (removes 3 of the 4 align terms)",
         "Reference, seed 2": "Reference, seed 2 (certainty: against seed 1)"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_482", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BEST, VERDICTS = load_script("best_checkpoint"), load_script("verdict_table")


def rows(path):
    """{(name of the run, metric): line} of a result table."""
    with open(path) as f:
        return {(r["name"], r["metric"]): r for r in csv.DictReader(f)}


def build_best(path):
    """The lines of the second table."""
    data = rows(path)
    gap = "gap (score minus the mean of the two references at their best checkpoints)"
    lines = [HEADS[1] + "".join(
        f" {name} at the best checkpoint | {name} {gap} | Certainty that {name} is worse at the best checkpoint | "
        f"Certainty that {name} is worse at 166k steps |" for name in ("GM-MASE", "GM-CRPS")),
        "|" + "---|" * 10]
    for name in dict.fromkeys(name for name, _ in data):
        cells = [EXTRA.get(name, name), f"{data[(name, 'gm_mase')]['best_stop_k']}k"]
        for metric in ("gm_mase", "gm_crps"):
            r = data[(name, metric)]
            cells += [f"{float(r['at_best']):.4f}", VERDICTS.signed(float(r["gap_best"])) if r["gap_best"] else "",
                      *(BEST.percent(r[key]) if r[key] else "" for key in ("certainty_best", "certainty_166k"))]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def build(path):
    data = rows(path)
    names = list(dict.fromkeys(name for name, _ in data))
    mase = data[(names[0], "gm_mase")]
    crps = data[(names[0], "gm_crps")]
    gap = "gap at 166k steps (score minus the mean of the two references)"
    lines = [f"| Change | GM-MASE at 166k steps | GM-MASE {gap} | Mean GM-MASE gap from 50k steps on | "
             "Scored steps with GM-MASE above the mean of the two references | "
             "GM-MASE verdict (noise of one training: the largest gap between the two references from 50k steps on, "
             f"{mase['noise']}) | GM-CRPS at 166k steps | GM-CRPS {gap} | "
             f"GM-CRPS verdict (noise of one training: {crps['noise']}) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        m, c = data[(name, "gm_mase")], data[(name, "gm_crps")]
        lines.append("| " + " | ".join([
            EXTRA.get(name, name), m["at_166k"] or "not scored yet", m["gap_166k"], m["gap_mean"], m["stops_above"],
            m["verdict"], c["at_166k"] or "not scored yet", c["gap_166k"], c["verdict"]]) + " |")
    return lines


def replace(text, head, new):
    """text with the table that starts with ``head`` replaced by the lines of ``new``."""
    start = next(i for i, line in enumerate(text) if line.startswith(head))
    end = next((i for i in range(start, len(text)) if not text[i].startswith("|")), len(text))
    return text[:start] + new + text[end:]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", type=Path, default=HERE.parent / "paper_ablations.md")
    p.add_argument("--table", type=Path, default=HERE.parent / "results" / "verdict_table.csv")
    p.add_argument("--best", type=Path, default=HERE.parent / "results" / "best_checkpoint.csv")
    p.add_argument("--check", action="store_true", help="print the lines that differ and write nothing")
    a = p.parse_args(argv)
    old = a.report.read_text().split("\n")
    new = replace(replace(old, HEADS[0], build(a.table)), HEADS[1], build_best(a.best))
    if a.check:
        changed = [(i, x, y) for i, (x, y) in enumerate(zip(old, new)) if x != y]
        for i, x, y in changed:
            print(f"line {i}: {x}\n  new: {y}")
        print(f"{len(changed)} lines differ, {len(old)} lines in the report, {len(new)} built")
        return
    a.report.write_text("\n".join(new))
    print(f"wrote {a.report} ({len(new)} lines)")


if __name__ == "__main__":
    main()
