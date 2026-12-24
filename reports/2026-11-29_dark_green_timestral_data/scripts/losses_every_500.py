"""The rows of the losses CSV of the base run of #489, or of its cooldown, at each 500th step, with
all the columns.

Source (read only): the losses CSV of the trainer, one row for each step (the first column is the
step). Output: results/train_losses_every_500.csv for the base run, and
results/train_losses_every_500_cooldown.csv for the cooldown (--run <base run>_cd125to1em6), with
the header and the text of each kept row unchanged. A step that is not a whole number, or that is
not above the step before it, stops the script before it writes.

Usage: python3 losses_every_500.py [--run <run>] [--losses <CSV>] [--out <report folder>]
                                   [--every 500]
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = "g166b_w320e6f6_timestral_mix"
RUN_CD = RUN + "_cd125to1em6"
# {run: the name of its output file}. {every} is the interval of the steps.
NAMES = {RUN: "train_losses_every_{every}.csv", RUN_CD: "train_losses_every_{every}_cooldown.csv"}
LOSSES = "/home/jupyter/cf_runs/cf-489/{run}/ckpt/{run}_losses.csv"


def kept_lines(path, every):
    """The header and the lines of the steps that ``every`` divides."""
    with open(path) as f:
        header = f.readline()
        if not header.startswith("step,"):
            raise SystemExit(f"{path}: the first column is not the step")
        out, last = [header], None
        for number, line in enumerate(f, start=2):
            text = line.split(",", 1)[0]
            if not text.isdigit():
                raise SystemExit(f"{path}, line {number}: the step {text!r} is not a whole number")
            step = int(text)
            if last is not None and step <= last:
                raise SystemExit(f"{path}, line {number}: the step {step} follows the step {last}")
            last = step
            if step % every == 0:
                out.append(line if line.endswith("\n") else line + "\n")
    return out, last


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", choices=list(NAMES), default=RUN)
    p.add_argument("--losses", help="the losses CSV of the trainer (default: the one of the run "
                                    "in its mirror on elisa)")
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    p.add_argument("--every", type=int, default=500)
    a = p.parse_args(argv)
    lines, last = kept_lines(a.losses or LOSSES.format(run=a.run), a.every)
    path = a.out / "results" / NAMES[a.run].format(every=a.every)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))
    print(f"wrote {path}: {len(lines) - 1} rows of {len(lines[0].split(','))} columns, "
          f"the last step of the source is {last}")


if __name__ == "__main__":
    main()
