"""The step time and the peak GPU memory of the run timestral_w4096_tau25_cw20 with --forecast-negatives paper and
matched (#513, implement brief round 10).

The script runs train.main of the code folder --code at the run configuration, with the same batch at each step (the
fixed stream of scripts/speed/bench_step.py): the forward, the backward, AdamW, the teacher update and the CSV row. The
time of a step: from its start to the start of the next step. The first --skip steps do not count (the CUDA start, the
compile). The losses CSV goes to --csv-dir/<label>/. For a CSV with the 2 sides of the negatives, the line also gives
the largest errors of the 2 identities of the CSV over the steps, and the means of k_f and k_h. Another job on the GPU
changes the step time: thus the line also gives each step time, their 10th percentile and their minimum.

    CUDA_VISIBLE_DEVICES=1 python3 step_time.py --code <code folder> --label matched \
        --batch-file batch_256x4096.pt --extra "--forecast-negatives matched" --csv-dir <folder> --out step_time.jsonl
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

# The command of timestral_w4096_tau25_cw20, without --steps and --run-name.
RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096", "--loss", "contrastive", "--contrastive-weight",
       "20", "--sigreg-e", "0.025", "--sigreg-h", "0.25", "--tau", "2.5"]
PARTS = ("l_floor", "gap_forecast", "gap_latent", "gap_negatives")


def csv_checks(path):
    """The largest |l_joint - the sum of its 4 parts| and |l_floor + gap_negatives - negatives_f - negatives_h| over
    the rows of a losses CSV, and the means of k_f and k_h. None for a CSV with no k_f."""
    with open(path) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if "k_f" not in rows[0]:
        return None
    return dict(joint_error=max(abs(r["l_joint"] - sum(r[k] for k in PARTS)) for r in rows),
                sides_error=max(abs(r["l_floor"] + r["gap_negatives"] - r["negatives_f"] - r["negatives_h"])
                                for r in rows),
                k_f=statistics.mean(r["k_f"] for r in rows), k_h=statistics.mean(r["k_h"] for r in rows),
                negatives_f=statistics.mean(r["negatives_f"] for r in rows),
                negatives_h=statistics.mean(r["negatives_h"] for r in rows))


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
                  mean_step_s=statistics.mean(step_s), p10_step_s=statistics.quantiles(step_s, n=10)[0],
                  min_step_s=min(step_s), step_s=step_s, peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                  csv=csv_checks(save_dir / "t_losses.csv"), utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    print(json.dumps(result), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
