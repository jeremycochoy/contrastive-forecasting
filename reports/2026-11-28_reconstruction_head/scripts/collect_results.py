"""Copy the small artefacts of the trial of #486 into results/.

Reads the folder of train_trial.sh and score_trial.sh, and the logs of the
runs in it. Writes into the report folder:
  results/per_config/<head tag>_all_results.csv  the 97 configs of each head
  results/losses/<variation>_s<seed>_losses_100.csv
                     the loss of head seed 20260722 for each variation: the
                     mean of each window of 100 steps, so that the mean of the
                     last 10 rows is the train_loss of trial_scores.csv
  results/speed.json the speed record of that seed for each variation, and the
                     control probe (the folder probe_sync)
  results/eval_times.txt  the time of the scores and the GPU memory of the
                     eval process, of each head
  results/train_trial.out, probe_sync.out, score_trial.out  the logs of the
                     runs (score_trial.out holds the log of the first score,
                     then the log of the other 14 heads),
                     results/train_log_excerpt.txt the first and the last 40
                     lines of train.log, without the progress lines
The paths in these files are relative: the folder of the trial is written as
cf_runs/cf-486/.

Usage: python3 collect_results.py [--base <folder>] [--out <report folder>] \
           [--mem-samples <csv of sample_gpu.py>]
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from compile_trial import BASE, PROBE, eval_seconds, trial_heads  # noqa: E402
from make_jobs import SEEDS  # noqa: E402

EVERY = 100
SEED = SEEDS[0]
RELATIVE = [(re.compile(r"/home/jupyter/cf_runs/cf-486/"), "cf_runs/cf-486/"),
            (re.compile(r"/home/jupyter/"), "~/")]
PROGRESS = re.compile(r"sps  ETA|-> New best|\[shared\] \d+ steps:")


def relative(text):
    for pattern, replacement in RELATIVE:
        text = pattern.sub(replacement, text)
    return text


def downsample(path, every=EVERY):
    """The rows of a loss CSV, one for each ``every`` steps: the mean of the
    window (the last value of the step and of the row count)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for i in range(0, len(rows), every):
        window = rows[i:i + every]
        out.append({key: (window[-1][key] if key in ("step", "hf_rows_consumed")
                          else statistics.fmean(float(r[key]) for r in window))
                    for key in rows[0]})
    return out


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v
                             for k, v in row.items()})


def wall_times(shard_log):
    """``{run number: seconds}``: the wall time of each eval process in one
    shard log (a stopped and restarted score has more than one)."""
    text = shard_log.read_text()
    return [float(x) for x in re.findall(r"Wall time of the eval: ([\d.]+) s", text)]


def memory(samples):
    """The samples of sample_gpu.py: ``{tag: max MiB}``, and the largest sum
    of the processes of one second."""
    peaks, sums = {}, {}
    if samples and samples.is_file():
        for line in samples.read_text().splitlines():
            second, _, tag, mib = line.split(",")
            peaks[tag] = max(peaks.get(tag, 0), int(mib))
            sums[second] = sums.get(second, 0) + int(mib)
    return peaks, max(sums.values(), default=0)


def eval_times(base, samples):
    """One line for each head: the sum of the times of the configs, the wall
    times of the eval processes, the configs, the peak GPU memory."""
    peaks, peak_sum = memory(samples)
    lines = ["head\tconfigs_seconds\twall_seconds_of_the_eval_processes\tconfigs\tpeak_gpu_mib"]
    for tag, variation, seed in trial_heads(30000):
        gift = base / "heads" / tag / "gift"
        walls = wall_times(gift / "shard_0" / "shard.log")
        n = len(re.findall(r"^\s+\[ *\d+/97\] ", (gift / "shard_0" / "shard.log").read_text(), re.M))
        lines.append(f"{variation}_s{seed}\t{eval_seconds(gift):.1f}\t"
                     f"{'+'.join(f'{w:.1f}' for w in walls)}\t{n}\t"
                     f"{peaks.get(tag, '')}")
    if peak_sum:
        lines += ["", f"the largest sum of the eval processes of one second: "
                      f"{peak_sum} MiB (nvidia-smi, one sample each second)"]
    return "\n".join(lines) + "\n"


def log_excerpt(path, count=40):
    """The first and the last lines of a log without its progress lines."""
    lines = [relative(x) for x in path.read_text().replace("\r", "\n").split("\n")
             if x.strip() and not PROGRESS.search(x)]
    middle = len(lines) - 2 * count
    skipped = [f"... ({middle} lines without the progress lines, not in this file)"]
    return "\n".join(lines[:count] + (skipped if middle > 0 else []) + lines[-count:]) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--mem-samples", type=Path, default=None)
    a = p.parse_args(argv)
    results = a.out / "results"
    for tag, variation, seed in trial_heads(30000):
        folder = a.base / "heads" / tag
        target = results / "per_config" / f"{tag}_all_results.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((folder / "gift" / "all_results.csv").read_text())
        if seed == SEED:
            write_csv(downsample(folder / f"qhead_{tag}_losses.csv"),
                      results / "losses" / f"{variation}_s{seed}_losses_{EVERY}.csv")
    records = {}
    for tag, variation, seed in trial_heads(30000):
        if seed == SEED:
            records[variation] = json.loads(
                (a.base / "heads" / tag / f"qhead_{tag}_speed.json").read_text())
    (probe,) = (a.base / PROBE).glob("*/*_speed.json")
    records["control_probe"] = json.loads(probe.read_text())
    (results / "speed.json").write_text(json.dumps(records, indent=1) + "\n")
    (results / "eval_times.txt").write_text(eval_times(a.base, a.mem_samples))
    for name, sources in (("train_trial.out", ["train_trial.out"]),
                          ("probe_sync.out", ["probe_sync.out"]),
                          ("score_trial.out", ["score_first.out", "score_trial.out"])):
        text = "".join((a.base / source).read_text() for source in sources
                       if (a.base / source).is_file())
        if text:
            (results / name).write_text(relative(text))
    (results / "train_log_excerpt.txt").write_text(log_excerpt(a.base / "logs" / "train.log"))
    print(f"artefacts -> {results}")


if __name__ == "__main__":
    main()
