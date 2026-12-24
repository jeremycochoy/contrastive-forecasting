"""The step time of the run timestral_w4096_tau25_cw1_ema0 with the code before and after round 8 of #513.

The script runs train.main of the code folder --code at the run configuration, with the same batch at each step (the
fixed stream of scripts/speed/bench_step.py): the forward, the backward, AdamW, the teacher update and the CSV row. The
time of a step: from its start to the start of the next step. The first --skip steps do not count (the CUDA start, the
compile). The losses CSV goes to --csv-dir/<label>/. For a CSV with l_floor, the line also gives the largest
|l_joint - (l_floor + gap_forecast + gap_latent + gap_negatives)| over the steps.

    CUDA_VISIBLE_DEVICES=0 python3 step_time.py --code <code folder> --label old --batch-file batch_256x4096.pt \
        --extra "--representation-pair false" --csv-dir <folder> --out step_time.jsonl
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed"))
from bench_step import fixed_stream  # noqa: E402

# The command of timestral_w4096_tau25_cw1 plus --ema-tau 0, without --steps and --run-name.
RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096", "--loss", "contrastive", "--contrastive-weight", "1",
       "--sigreg-e", "0.025", "--sigreg-h", "0.25", "--tau", "2.5", "--ema-tau", "0"]
PARTS = ("l_floor", "gap_forecast", "gap_latent", "gap_negatives")


def identity_error(path):
    """The largest |l_joint - the sum of its 4 parts| over the rows of a losses CSV, or None with no l_floor."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if "l_floor" not in rows[0]:
        return None
    return max(abs(float(r["l_joint"]) - sum(float(r[k]) for k in PARTS)) for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True, help="the folder of the code")
    p.add_argument("--label", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--skip", type=int, default=20, help="the first steps, which do not count")
    p.add_argument("--batch-file", required=True, help="a (x, freq ids, seasonality ids) file of make_batch.py")
    p.add_argument("--extra", default="", help="more flags of train.py, separated by spaces")
    p.add_argument("--csv-dir", required=True)
    p.add_argument("--out", required=True, help="a JSON lines file: one line is added")
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    import data
    import train
    data.batches = fixed_stream(args.batch_file, args.batch_size)
    marks, lr_at = [], train.lr_at

    def step_start(step, a):   # the first call of each step
        marks.append(time.perf_counter())
        return lr_at(step, a)
    train.lr_at = step_start
    save_dir = Path(args.csv_dir) / args.label
    torch.cuda.reset_peak_memory_stats()
    train.main(RUN + ["--batch-size", str(args.batch_size), "--steps", str(args.steps + 1), "--save-every", "1000000",
                      "--save-at", "", "--log-every", "1000000", "--save-dir", str(save_dir), "--run-name", "t"]
               + args.extra.split())
    for name in ("t_final.pth", "t_final_optimizer.pth"):
        (save_dir / name).unlink()
    step_s = [b - a for a, b in zip(marks[:-1], marks[1:])][args.skip:]
    result = dict(label=args.label, code=str(Path(args.code).resolve()), batch_size=args.batch_size, extra=args.extra,
                  gpu=torch.cuda.get_device_name(), steps_counted=len(step_s), median_step_s=statistics.median(step_s),
                  mean_step_s=statistics.mean(step_s), peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
                  identity_error=identity_error(save_dir / "t_losses.csv"),
                  utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    print(json.dumps(result), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
