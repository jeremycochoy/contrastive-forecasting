"""The speed of the training step of train.py (#513, implement brief round 7): steps per second of the code folder
--code at the run configuration (--arch timestral --query-tokens --window 4096).

The script runs train.main of the code folder, thus the full loop of a step: the batch, the forward, the backward,
AdamW, the EMA update and the CSV row. --data stream reads the Hub stream (HF_TOKEN in the environment). --data fixed
gives each step the same batch (the first rows of the file of --batch-file): the speed of the step without the data.
The time of a step: from its start to the start of the next step. The step ends with a sync (the CSV row), thus this is
the time of the GPU work and of the CPU work of the step. The first --skip steps do not count: the CUDA start, the
compile and the fill of the stream.

    CUDA_VISIBLE_DEVICES=0 python3 bench_step.py --code <code folder> --batch-size 64 --steps 60 --out bench.json
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

RUN = ["--arch", "timestral", "--query-tokens", "--window", "4096"]


def fixed_stream(path, rows):
    """A stream that gives the same batch at each step: the first `rows` rows of the file."""
    x, freq, seas = torch.load(path)

    def batches(*a, **k):
        def gen():
            while True:
                yield x[:rows].clone(), freq[:rows].clone(), seas[:rows].clone()
        return gen()
    return batches


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True, help="the folder of the code")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--loss", choices=("align", "contrastive"), default="align")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--skip", type=int, default=20, help="the first steps, which do not count")
    p.add_argument("--data", choices=("stream", "fixed"), default="fixed")
    p.add_argument("--batch-file", help="--data fixed: a (x, freq ids, seasonality ids) file of make_batch.py")
    p.add_argument("--extra", default="", help="more flags of train.py, separated by spaces")
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True, help="a JSON lines file: one line is added")
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    import data
    import train
    if args.data == "fixed":
        data.batches = fixed_stream(args.batch_file, args.batch_size)
    marks = []
    lr_at = train.lr_at

    def step_start(step, a):   # the first call of each step
        marks.append(time.perf_counter())
        return lr_at(step, a)
    train.lr_at = step_start
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        train.main(RUN + ["--loss", args.loss, "--batch-size", str(args.batch_size), "--steps", str(args.steps + 1),
                          "--save-every", "1000000", "--save-at", "", "--log-every", "1000000",
                          "--save-dir", tmp, "--run-name", "bench"] + args.extra.split())
    step_s = [b - a for a, b in zip(marks[:-1], marks[1:])][args.skip:]
    result = dict(label=args.label, code=args.code, batch_size=args.batch_size, loss=args.loss, data=args.data,
                  extra=args.extra, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  steps_counted=len(step_s), median_step_s=statistics.median(step_s),
                  steps_per_s=len(step_s) / sum(step_s), peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
                  utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    print(json.dumps(result), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
