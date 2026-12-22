"""The peak GPU memory of the trainer at width 512 ([F]: 8 heads of 64, muP based on [E]) against width 256 ([E]),
cf#513, for an estimate at batch 64 and window 32,768.

Each case runs train.py with the FLAGS of [E] or [E + L_rep] (window 32,768, patch 16, 6 + 6 layers, the compiled
layers and the fused kernels) at a batch smaller than 64, for --steps steps. The rows come from the corpus of
tests/data: the memory of a step of the trainer follows the shapes, not the values. A sampler reads the memory of the
trainer process in nvidia-smi every 0.2 s, as first_steps.py of the box records. The peak of a batch of B rows is
a + b B: the fit of the 2 batches of each width gives the peak at 64 rows. The ratio of the 2 widths at 64 rows,
times the peak of [E] on an RTX 5090, gives the estimate for the box. These peaks: 21,700 MiB for the trainer of
[E], and 23,778 MiB for that of [E + L_rep].

    python3 trainer_memory_w512.py --code <dir of train.py> --out <file.jsonl> [--batches 8,16] [--steps 12]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

E = ["--arch", "timestral", "--query-tokens", "--ema-schedule", "ramp", "--window", "32768", "--covariates",
     "--arma-ratio", "0.03125", "--composite-ratio", "0.0625", "--crossfade-ratio", "0.078125", "--mixup-p", "0.3",
     "--seed", "1", "--lr", "1e-3", "--warmup", "5", "--schedule", "linear", "--width", "256", "--heads", "8",
     "--patch", "16", "--forecast-block", "64", "--late-queries", "off", "--latent-sphere", "true"]
L_REP = {"": ["--rep-weight", "0"], "+L_rep": ["--rep-weight", "1", "--rep-positive", "constant"]}
F = ["--width", "512", "--mup", "true", "--mup-base-width", "256", "--mup-base-layers", "6", "--mup-init-input", "1",
     "--mup-init-output", "1"]
ALLOC = {"": "", "+L_rep": "expandable_segments:True"}   # the allocators of the trainers of [E] and [E + L_rep]
BOX_PEAK = {"": 21700, "+L_rep": 23778}                 # the peaks of [E] and [E + L_rep] on an RTX 5090 (cf-513as)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of train.py, with tests/data")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--batches", default="8,16", help="the 2 batches of each case")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--rep", default=",+L_rep", help="the cases of L_rep: '' ([E]) and '+L_rep'")
    return p.parse_args(argv)


def write(out, record):
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(out, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def process_mib(pid):
    """The GPU memory of the process ``pid`` in nvidia-smi, in MiB (0 before its first allocation)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(m) for p, m in (line.split(",") for line in out.splitlines() if line.strip()) if int(p) == pid)


def peak_of(cmd, env):
    """(the peak GPU memory of the process of ``cmd`` in MiB, its return code, the last lines of its output)."""
    peak, proc = [0], subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def sample():
        while proc.poll() is None:
            peak[0] = max(peak[0], process_mib(proc.pid))
            time.sleep(0.2)
    sampler = threading.Thread(target=sample)
    sampler.start()
    lines = proc.stdout.read().splitlines()
    proc.wait()
    sampler.join()
    return peak[0], proc.returncode, lines[-3:]


def fit_at(peaks, batches, batch):
    """The peak at ``batch`` rows of the line through the peaks {batch: MiB} of the 2 batches."""
    (b0, p0), (b1, p1) = ((b, peaks[b]) for b in batches)
    return p1 + (p1 - p0) / (b1 - b0) * (batch - b1)


def main(argv=None):
    args = parse_args(argv)
    data = os.path.join(args.code, "tests", "data")
    corpus = ["--data-root", os.path.join(data, "corpus"), "--data-index", os.path.join(data, "index.json.gz")]
    batches = [int(b) for b in args.batches.split(",")]
    peaks = {}
    for rep in args.rep.split(","):
        for width, flags in ((256, []), (512, F)):
            for batch in batches:
                with tempfile.TemporaryDirectory() as tmp:
                    cmd = [sys.executable, os.path.join(args.code, "train.py"), *E, *L_REP[rep], *flags, *corpus,
                           "--batch-size", str(batch), "--steps", str(args.steps), "--save-every", "1000000",
                           "--save-at", "", "--log-every", "4", "--save-dir", tmp, "--run-name", "m"]
                    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=ALLOC[rep])
                    peak, code, tail = peak_of(cmd, env)
                peaks[(rep, width, batch)] = peak
                write(args.out, {"phase": "case", "rep": rep, "width": width, "batch": batch, "peak_mib": peak,
                                 "returncode": code, "tail": tail})
        fit = {width: fit_at({b: peaks[(rep, width, b)] for b in batches}, batches, 64) for width in (256, 512)}
        estimate = BOX_PEAK[rep] * fit[512] / fit[256]
        write(args.out, {"phase": "estimate", "rep": rep, "peak_at_64_mib": fit, "ratio_512_256": fit[512] / fit[256],
                         "box_peak_256_mib": BOX_PEAK[rep], "estimate_512_mib": estimate})


if __name__ == "__main__":
    main()
