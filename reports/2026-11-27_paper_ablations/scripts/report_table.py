"""The verdict table of paper_ablations.md (#482), from results/verdict_table.csv
(scripts/verdict_table.py): replaces the table at the end of the report.

The columns: the change, the GM-MASE at 166k steps, its gap (the score minus the mean of the two
references) at 166k, its mean gap from 50k on, its scored steps above this mean, its verdict with
the noise, and the value, gap and verdict of the GM-CRPS. A row with no 166k score gives
"not scored yet".
Two labels state what the row changes besides its name (notes on the rows in EXECUTION_LOG.md).

Usage: python3 report_table.py [--report <paper_ablations.md>] [--table <verdict_table.csv>]
"""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTRA = {"Instance normalization":
         "Instance normalization (the losses use only the anchors whose next patch follows the context, and "
         "the head target is the last 15 % to 50 % of the window, as in uni2ts)",
         "L_align at distance 1": "L_align at distance 1 (removes 3 of the 4 align terms)"}


def rows(path):
    """{(row, metric): row dict} of verdict_table.csv."""
    with open(path) as f:
        return {(r["name"], r["metric"]): r for r in csv.DictReader(f)}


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
        scored = bool(m["at_166k"])
        lines.append("| " + " | ".join([
            EXTRA.get(name, name), m["at_166k"] or "not scored yet", m["gap_166k"], m["gap_mean"], m["stops_above"],
            m["verdict"], c["at_166k"] or "not scored yet", c["gap_166k"], c["verdict"]]) + " |")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", type=Path, default=HERE.parent / "paper_ablations.md")
    p.add_argument("--table", type=Path, default=HERE.parent / "results" / "verdict_table.csv")
    p.add_argument("--check", action="store_true", help="print a diff of the table lines and write nothing")
    a = p.parse_args(argv)
    text = a.report.read_text().split("\n")
    start = next(i for i, line in enumerate(text) if line.startswith("| Change |"))
    end = next((i for i in range(start, len(text)) if not text[i].startswith("|")), len(text))
    new = build(a.table)
    if a.check:
        for i, (old, row) in enumerate(zip(text[start:end], new)):
            if old != row:
                print(f"line {i}: {old}\n  new: {row}")
        print(f"{len(text[start:end])} lines in the report, {len(new)} built")
        return
    a.report.write_text("\n".join(text[:start] + new + text[end:]))
    print(f"wrote {a.report} ({len(new)} table lines)")


if __name__ == "__main__":
    main()
