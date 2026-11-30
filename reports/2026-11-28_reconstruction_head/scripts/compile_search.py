"""Compile the search of #486 after the trial: one line for each scored head.

Reads the folders of run_search.sh (the base folders), and the control head
of #425 (the attention head of the same backbone). Writes
results/search_scores.csv into the report folder. A head with other than the
97 configs of the control head is refused, with its name.

The columns:
  gm_mase, gm_crps     geometric mean over the configs of the metric divided by
                       the metric of Seasonal Naive (src/gift_scores.py)
  train_loss           mean of the training loss over the last 1,000 steps
  loss_to_attention    train_loss minus the same mean for the control head.
                       All heads read one stream, so the steps are the same
                       batches. The control head trains with dropout 0.1, so
                       its loss holds it
  spikes               the steps after 2,000 (the warm-up is over) with a loss 0.02 above the loss of
                       block_wide of the trial at the same step
  steps_per_second     the speed of the process that trained the head

Usage:  python3 compile_search.py --out <report folder> <base folder> ...
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path[:0] = [str(REPO), str(HERE)]

from compile_trial import (CONFIGS, CONTROL, LAST, NAIVE, NAME,  # noqa: E402
                           RUN, scores)
from src.gift_scores import CRPS_COLUMN, MASE_COLUMN, read_column  # noqa: E402

TRIAL = Path("/home/jupyter/cf_runs/cf-486/trial")
SPIKE = 0.02
START = 2000


def loss_list(path):
    """The loss of each step, on f^(0)."""
    with open(path) as f:
        return [float(r.get("loss_f0") or r["loss"]) for r in csv.DictReader(f)]


def last_mean(values, n=LAST):
    return statistics.fmean(values[-n:])


def control_losses():
    (path,) = CONTROL.glob("qhead_*_losses.csv")
    return loss_list(path)


def block_wide_losses():
    (path,) = TRIAL.glob(
        f"heads/*_h30k_block_wide_s20260722/qhead_*_losses.csv")
    return loss_list(path)


def head_line(folder, control, reference):
    """The line of one scored head."""
    name = re.search(r"_h30k_(.+)_s(\d+)$", folder.name)
    gift = folder / "gift"
    losses = loss_list(folder / f"qhead_{folder.name}_losses.csv")
    speed = json.loads((folder / f"qhead_{folder.name}_speed.json").read_text())
    n = min(len(losses), len(reference))
    table = read_column(gift / "all_results.csv", MASE_COLUMN)
    if len(table) != CONFIGS:
        raise SystemExit(f"{folder.name}: {len(table)} configs, not {CONFIGS}")
    return {"variation": name[1], "seed": name[2], **scores(gift),
            "train_loss": last_mean(losses),
            "loss_to_attention": last_mean(losses) - last_mean(control),
            "spikes": sum(losses[i] > reference[i] + SPIKE
                          for i in range(START, n)),
            "params": speed["head_params"], "steps": speed["steps"],
            "steps_per_second": speed["steps_per_second"],
            "head": folder.name}


def attention_line(control):
    """The line of the control head. Its loss is that of its own training."""
    return {"variation": "attention head", "seed": "20260722",
            **scores(CONTROL / "gift"), "train_loss": last_mean(control),
            "loss_to_attention": 0.0, "spikes": 0, "params": 2512784,
            "steps": len(control), "steps_per_second": None, "head": RUN}


def compile_search(bases, out):
    control, reference = control_losses(), block_wide_losses()
    lines = [head_line(folder, control, reference)
             for base in bases
             for folder in sorted(Path(base).glob("heads/*"))
             if (folder / "gift" / "all_results.csv").is_file()]
    lines.sort(key=lambda line: line["gm_mase"])
    lines.append(attention_line(control))
    path = Path(out) / "results" / "search_scores.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    print(f"{len(lines)} lines -> {path}")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="the report folder")
    p.add_argument("bases", nargs="+")
    a = p.parse_args(argv)
    compile_search(a.bases, a.out)


if __name__ == "__main__":
    main()
