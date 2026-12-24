"""Copy the result rows of each stop of the base run of #489 and of its cooldown into the report
folder.

Source (read only): <ff>/heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv, one row for
each GIFT-Eval configuration, and machine.txt of the same folder.
Output: results/per_config/<run>_bb<k>k.csv (the same bytes) and results/per_config/README.md
(one line for each file: the stop, the source path and the line of machine.txt).
A stop with no file, or with other than 97 configurations, stops the script before a copy.

Usage: python3 per_config.py [--ff <score folder>] [--out <report folder>]
"""
import argparse
import csv
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
FF = "/home/jupyter/cf_runs/cf-489/ff"
RUN = "g166b_w320e6f6_timestral_mix"
# (run, stops in thousands of steps): the runs and the stops of score_table.RUNS. The second run is
# the cooldown from the 125k save of the first one.
RUNS = [(RUN, (10, 25, 50, 75, 100, 125, 150, 166)),
        (RUN + "_cd125to1em6", (140, 150, 166))]
CONFIGS = 97
HEAD = "h30k_control"


def source(ff, run, k):
    """The eval folder of a stop."""
    return Path(ff) / "heads" / "eval" / f"{run}_bb{k}k_{HEAD}"


def stops():
    """(run, stop) of each file, in the order of RUNS."""
    return [(run, k) for run, ks in RUNS for k in ks]


def configs(path):
    with open(path, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def check(ff):
    """Stop on a stop with no file or with other than 97 configurations."""
    for run, k in stops():
        path = source(ff, run, k) / "gift" / "all_results.csv"
        if not path.is_file():
            raise SystemExit(f"{run} {k}k: no file {path}")
        if configs(path) != CONFIGS:
            raise SystemExit(f"{run} {k}k: {configs(path)} configurations in {path}, "
                             f"not {CONFIGS}")


def readme(ff):
    lines = [f"# The result rows of each stop of `{RUN}` and of its cooldown (#489)", "",
             "Each file is a copy of `gift/all_results.csv` of one stop: one row for each of the "
             f"{CONFIGS} GIFT-Eval configurations, with the forecast head `{HEAD}`. "
             "`scripts/per_config.py` makes the copies from the score folder on elisa.", "",
             f"| Stop | File | Source (`{Path(ff) / 'heads' / 'eval'}/`) | machine.txt |",
             "|---|---|---|---|"]
    for run, k in stops():
        folder = source(ff, run, k)
        machine = (folder / "machine.txt").read_text().strip()
        lines.append(f"| {k}k | `{run}_bb{k}k.csv` | `{folder.name}/gift/all_results.csv` | "
                     f"{machine} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ff", default=FF, help="the score folder of the run")
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    a = p.parse_args(argv)
    check(a.ff)
    out = a.out / "results" / "per_config"
    out.mkdir(parents=True, exist_ok=True)
    for run, k in stops():
        shutil.copyfile(source(a.ff, run, k) / "gift" / "all_results.csv",
                        out / f"{run}_bb{k}k.csv")
    (out / "README.md").write_text(readme(a.ff))
    print(f"wrote {len(stops())} files of {CONFIGS} configurations and README.md to {out}")


if __name__ == "__main__":
    main()
