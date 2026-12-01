"""Write the jobs file of the reconstruction heads of #486.

One job for each backbone, variation and head seed. A job has the flags of
the control head of #425 (results/control_job.jsonl, from head_eval_bb.sh and
follow_multi.sh), with these changes only:
  - the head of the variation (VARIATIONS) in place of the transformer
  - --head-seed, the seed of the init. --seed, the seed of the stream, stays.
  - the paths and the run name, and what the options below set.
train_heads_tf32.py of #425 trains the jobs of one file in one process: one
data stream, and one backbone pass a step for each backbone.

The variation `control` is the control head (no --head-seed). It is for the
speed probe of train_trial.sh.

Usage:
    python3 make_jobs.py --heads <folder> --out jobs.jsonl \
        --backbone <name>=<checkpoint> [--backbone ...] \
        [--variations block,linear] [--seeds 20260722,20260723] [...]
It skips a head that has its final file.
"""
import argparse
import json
import re
import shlex
from pathlib import Path

BLOCK = ["--head-arch", "resblock"]
WIDE = ["--head-hidden-dim", "1280"]
K3 = ["--head-rollout-depth", "3"]
CONTROL = ("--head-arch transformer --head-num-layers 2 --head-nhead 8 "
           "--head-ffn-mult 4.0 --head-causal true --head-train-input "
           "e_then_f --head-dropout 0.1").split()
VARIATIONS = {"block": BLOCK, "block_wide": BLOCK + WIDE,
              "block_k3": BLOCK + K3, "block_wide_k3": BLOCK + WIDE + K3,
              "linear": ["--head-arch", "linear"], "control": CONTROL}
TRIAL = [name for name in VARIATIONS if name != "control"]


# A head of the search after the trial: b<blocks>_w<hidden width>, then
# _layer, _final or _sphere (the norm), _gate (SwiGLU), _drop<percent>, _k<rolled copies>,
# _c<percent> (the weight of the copies), _lr<rate in 1e-4>, _warm<steps of the
# warm-up of the rate> and _cosine or _wsd (the schedule of the rate. The
# control head has a constant rate). A last _fp32 trains the head on the latents
# of a fp32 pass; with no _fp32, the pass is in fp16.
SEARCH = re.compile(r"b(\d+)_w(\d+)(?:_(layer|final|sphere))?(_gate)?(?:_drop(\d+))?"
                    r"(?:_k(\d+))?(?:_c(\d+))?(?:_lr(\d+))?(?:_warm(\d+))?"
                    r"(?:_(cosine|wsd))?(_fp32)?")


def head_flags(variation):
    """The flags of the head of a variation. A head of the search trains on
    the latents of a fp16 pass, or of a fp32 pass with _fp32."""
    if variation in VARIATIONS:
        return VARIATIONS[variation]
    (blocks, hidden, norm, gate, drop, depth, share, rate, warm,
     schedule, fp32) = SEARCH.fullmatch(variation).groups()
    values = {"--head-hidden-dim": hidden, "--head-blocks": blocks,
              "--head-norm": norm, "--head-rollout-depth": depth,
              "--head-copy-share": share and str(int(share) / 100),
              "--head-block-dropout": drop and str(int(drop) / 100),
              "--lr": rate and f"{rate}e-4", "--warmup-steps": warm,
              "--schedule": schedule, "--pass-dtype": "fp32" if fp32 else "fp16"}
    return BLOCK + (["--head-gated"] if gate else []) + [
        part for flag, value in values.items() if value
        for part in (flag, value)]
SEEDS = [20260722, 20260723, 20260724]
SHAPE = "--d-model 320 --n-heads 8 --num-layers 6"


def steps_name(steps):
    """30000 -> 30k, 500 -> 500: the head steps in a tag."""
    return f"{steps // 1000}k" if steps % 1000 == 0 else str(steps)


def head_tag(backbone, steps, variation, seed):
    """The name of a head: its folder, and its files after ``qhead_``."""
    return f"{backbone}_h{steps_name(steps)}_{variation}_s{seed}"


def job_flags(checkpoint, heads, tag, variation, seed, a):
    """The flags of one job of the head trainer."""
    head = head_flags(variation) + (
        [] if variation == "control" else ["--head-seed", str(seed)])
    return [
        "--backbone-path", str(checkpoint), "--encoder-source", "student",
        "--device", a.device, "--quantile-head", "--grad-clip", "1.0",
        "--forecast-len", "16", "--batch-size", str(a.batch_size), "--lr",
        "1e-3", "--total-steps", str(a.steps), "--save-every",
        str(a.save_every), "--log-every", str(a.log_every), "--save-dir",
        str(Path(heads) / tag), "--run-name", f"qhead_{tag}", "--seed",
        "20260722", "--hf-repo", "jeremycochoy/gift-pretrain-full-4096",
        "--hf-path", "small_v1", *head, "--t-raw", "4096", "--n-channels",
        "1", *shlex.split(a.shape), "--encoder-type", "gru",
        "--rev-norm-kind", "ewma", "--rev-norm-span", "128",
        "--freq-emb-dim", "3", "--seasonality-emb-dim", "3",
        *shlex.split(a.extra)]


def make_jobs(a):
    """The flags of each head with no final file, in the order of the trial."""
    jobs = []
    for backbone in a.backbone:
        name, checkpoint = backbone.split("=", 1)
        for variation in a.variations.split(","):
            for seed in map(int, a.seeds.split(",")):
                tag = head_tag(name, a.steps, variation, seed)
                if not (Path(a.heads) / tag / f"qhead_{tag}_final.pth").exists():
                    jobs.append(job_flags(checkpoint, a.heads, tag, variation,
                                          seed, a))
    return jobs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--heads", required=True, help="the folder of the heads")
    p.add_argument("--out", required=True, help="the jobs file")
    p.add_argument("--backbone", action="append", required=True,
                   help="<name>=<checkpoint>, one for each backbone")
    p.add_argument("--variations", default=",".join(TRIAL))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)),
                   help="the head seeds")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--shape", default=SHAPE, help="the backbone shape flags")
    p.add_argument("--extra", default="", help="more flags for each job")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    jobs = make_jobs(a)
    Path(a.out).write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(f"{len(jobs)} jobs -> {a.out}")


if __name__ == "__main__":
    main()
