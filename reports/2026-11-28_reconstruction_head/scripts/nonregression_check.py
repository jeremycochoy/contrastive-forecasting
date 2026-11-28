"""Compare the heads of before #486 in two code folders, bit for bit.

Each job is one head that the trainer knew before #486, on a tiny backbone, 4
steps on the CPU. The head trainer of each folder trains each job alone, and
the shared trainer of each folder trains the jobs of one data stream in one
process. The loss rows and the final head of a job must be equal in the two
folders, for the solo runs and for the shared run. Then the GIFT-Eval script
of each folder scores five of the heads on two small configs: the result
table and the summary must be equal.

The backbones and the corpus come from the tests of --new.

Usage (CPU):
    CUDA_VISIBLE_DEVICES= python3 nonregression_check.py \
        --old <code folder> --new <code folder> --out <folder>
"""
import argparse
import csv
import filecmp
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

GIFT = "experiments/2026-04-13_gift-eval/scripts"
SHAPE = ("--t-raw 4096 --n-channels 1 --d-model 16 --n-heads 2 --num-layers 1 "
         "--encoder-type gru --rev-norm-kind ewma --rev-norm-span 128").split()
BASE = ("--device cpu --grad-clip 1.0 --forecast-len 16 --batch-size 8 "
        "--lr 1e-3 --total-steps 4 --save-every 2 --log-every 2 "
        "--seed 20260722").split() + SHAPE
TRANSFORMER = ("--quantile-head --head-arch transformer --head-num-layers 2 "
               "--head-nhead 2 --head-dropout 0.1").split()
E_THEN_F = [*TRANSFORMER, "--head-train-input", "e_then_f"]
QUANTILE = ["--quantile-head"]
OLD_DATA = "--mix-ratio 1.0 --hf-repo none --hf-path none".split()
RECON = ["--reconstruction", "encoder"]
# name: (backbone, the stream of #419 or the old data, flags)
JOBS = {
    "control": ("sphere", "corpus", E_THEN_F),
    "control_ewma": ("ewma_pad", "corpus", E_THEN_F),
    "transformer_f_only": ("sphere", "corpus", TRANSFORMER),
    "linear_f_only": ("sphere", "corpus", [*QUANTILE, "--head-arch", "linear"]),
    "linear_point": ("sphere", "corpus", ["--head-arch", "linear"]),
    "gru": ("ewma_pad", "corpus", QUANTILE),
    "bank": ("bank", "corpus", E_THEN_F),
    "bank_linear": ("bank", "corpus", [*QUANTILE, "--head-arch", "linear"]),
    "bank_row4": ("meanstd", "corpus", E_THEN_F),
    "recon": ("sphere", "corpus", [*TRANSFORMER, *RECON]),
    "recon_linear_bank": ("bank", "corpus", [
        *QUANTILE, "--head-arch", "linear", *RECON]),
    "family_shared": ("sphere", "corpus", [*E_THEN_F, "--freq-family",
                                           "shared"]),
    "family_heads_draw": ("sphere", "corpus", [
        *E_THEN_F, "--freq-family", "heads", "--freq-family-rule", "draw"]),
    "blocks": ("sphere", "corpus", [*E_THEN_F, "--head-block-sizes",
                                    "16,32,64,128"]),
    "blocks_sep": ("sphere", "corpus", [
        *E_THEN_F, "--head-block-sizes", "16,32,64,128",
        "--head-block-trunks", "separate"]),
    "old_control": ("ewma", "old", E_THEN_F),
    "old_gru_point": ("ewma", "old", []),
    "old_mixed_rollout": ("ewma", "old", ["--mixed-rollout", "4"]),
    "old_recon_forecaster": ("ewma", "old", [
        *E_THEN_F, "--reconstruction", "forecaster"]),
    "old_gaussian": ("ewma", "old", [
        "--head-arch", "transformer-gaussian", "--head-num-layers", "1",
        "--head-nhead", "2", "--reconstruction", "forecaster"]),
    "old_wsd": ("ewma", "old", [*TRANSFORMER, "--schedule", "wsd",
                                "--warmup-steps", "2"]),
}
SCORED = {"control": "sphere", "linear_f_only": "sphere", "bank": "bank",
          "family_shared": "sphere", "blocks": "sphere"}
CONFIGS, CONFIG_COUNT = r"^(hospital|us_births/M)/short$", 2


def env_of(code):
    return dict(os.environ, PYTHONPATH=str(code), CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")


def run(code, script, argv, log):
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, str(Path(code) / GIFT / script),
                             *map(str, argv)], stdout=f, cwd=code,
                            stderr=subprocess.STDOUT, env=env_of(code)).returncode
    assert rc == 0, f"{script} ended with {rc}: see {log}"


def make_inputs(new, out):
    """The tiny backbones, and the flags of each stream."""
    sys.path.insert(0, str(new))
    from tests import test_425_encoder_reconstruction as base
    from tests.test_419_gift_pretrain import build_corpus, write_index
    from tests.test_486_residual_block_head import sphere_model
    for name, model in {"sphere": sphere_model(), "bank": base.bank_model(),
                        "ewma": base.ewma_model(),
                        "ewma_pad": base.ewma_model(zero_pad=True),
                        "meanstd": base.meanstd_model()}.items():
        torch.save(model.state_dict(), out / f"{name}.pth")
    folder, index, _ = build_corpus(out / "corpus")
    return {"corpus": ["--gift-pretrain-root", str(folder),
                       "--gift-pretrain-index", str(write_index(out, index))],
            "old": OLD_DATA}


def argv_of(name, out, root, streams):
    backbone, stream, flags = JOBS[name]
    return ["--backbone-path", str(out / f"{backbone}.pth"), *BASE, *flags,
            *streams[stream], "--save-dir", str(root / name), "--run-name",
            name]


def train(code, out, root, streams):
    """Each job alone, then the jobs of each stream in one process."""
    for name in JOBS:
        (root / "solo" / name).mkdir(parents=True)
        run(code, "train_forecasting_head.py",
            argv_of(name, out, root / "solo", streams),
            root / "solo" / name / "run.log")
    for stream in streams:
        jobs = [n for n, job in JOBS.items() if job[1] == stream]
        path = root / f"jobs_{stream}.jsonl"
        path.write_text("".join(json.dumps(argv_of(
            n, out, root / "shared", streams)) + "\n" for n in jobs))
        run(code, "train_forecasting_heads_shared.py", ["--jobs", path],
            root / f"shared_{stream}.log")


def score(code, out, root):
    for name, backbone in SCORED.items():
        run(code, "eval_gift_eval_official.py", [
            "--backbone-path", out / f"{backbone}.pth", "--head-path",
            root / "solo" / name / f"{name}_final.pth", "--output-dir",
            root / "score" / name, "--strategy", "B4", "--forecast-len", "16",
            "--device", "cpu", "--forecast-batch-size", "64",
            "--config-filter", CONFIGS, "--head-nhead", "2", *SHAPE],
            root / f"score_{name}.log")


def same_head(a, b):
    a, b = (torch.load(p, map_location="cpu", weights_only=True)
            for p in (a, b))
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def compare(out):
    """One line for each job and each scored head. Returns the failures."""
    old, new, failed = out / "old", out / "new", []

    def line(name, same):
        print(f"{name}: {'EQUAL' if same else 'DIFFERENT'}", flush=True)
        if not same:
            failed.append(name)
    for mode in ("solo", "shared"):
        for name in JOBS:
            part = Path(mode) / name
            rows = [list(csv.reader(open(side / part / f"{name}_losses.csv")))
                    for side in (old, new)]
            files = [f"{name}_{stop}.pth" for stop in ("0k", "final")]
            line(f"{mode} {name} ({len(rows[0]) - 1} steps)",
                 rows[0] == rows[1] and len(rows[0]) == 5
                 and same_head(old / part / files[-1], new / part / files[-1]))
    for name in SCORED:
        tables = ["all_results.csv", "summary.txt"]
        pairs = [(old / "score" / name / t, new / "score" / name / t)
                 for t in tables]
        count = len(list(csv.reader(open(pairs[0][0])))) - 1
        line(f"score {name} ({count} configs)", count == CONFIG_COUNT and all(
            filecmp.cmp(a, b, shallow=False) for a, b in pairs))
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    streams = make_inputs(a.new, a.out)
    for side, code in (("old", a.old), ("new", a.new)):
        train(code, a.out, a.out / side, streams)
        score(code, a.out, a.out / side)
    failed = compare(a.out)
    print(f"{len(JOBS)} heads, solo and shared, and {len(SCORED)} scores: "
          f"{len(failed)} different")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
