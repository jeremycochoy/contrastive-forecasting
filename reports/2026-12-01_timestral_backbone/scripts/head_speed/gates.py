"""Gates 1 and 2 of the head speed round (cf#513, implement_head_brief.md): the frozen latents and the head gradients of
one code against another.

dump: train_head.main of a code folder runs --steps steps on the batches of dump_batches.py, as head_run.py does. The
AdamW step does nothing, thus each step reads the head at its init (--seed). The file gets, for each step, h (the
latents of the encoder), q (the query tokens of the forecaster) and the gradient of the head before clip_grad_norm_.
--dtype fp32 runs the backbone pass in float32 with no TF32 anywhere (the equations). --dtype as-trained runs the pass
dtype of the recipe (fp16) and TF32 in the head, as a head run does.
compare: the relative L2 distance |a - b| / |b| of h, q and the gradient, the mean over the steps.
    python3 gates.py dump <code folder> <backbone> <batch folder> --dtype fp32 --out base_fp32.pt [-- <flags>]
    python3 gates.py compare a.pt b.pt
"""
import argparse
import glob
import json
import os
import sys

import torch


def saved_batches(folder):
    """The batches of the first file of the folder, in order."""
    return iter(torch.load(sorted(glob.glob(os.path.join(folder, "batches_*.pt")))[0], weights_only=False))


def dump(args, flags):
    sys.path.insert(0, os.path.abspath(args.code))
    import data
    import train_head
    data.real_draw_batches = data.real_batches = lambda *a, **k: saved_batches(args.batches)
    if args.dtype == "fp32":
        for recipe in train_head.HEADS.values():
            recipe["pass_dtype"] = "fp32"
        load = train_head.M.load_backbone

        def load_fp32(*a, **k):   # after main turns TF32 on
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            return load(*a, **k)
        train_head.M.load_backbone = load_fp32
    steps, frozen, query = [], train_head.frozen_latents, train_head.query_pass

    def keep_h(*a, **k):
        f, h = frozen(*a, **k)
        steps.append({"h": h.float().cpu()})
        return f, h

    def keep_q(*a, **k):
        copies, targets = query(*a, **k)
        steps[-1]["q"] = copies[0].float().cpu()
        return copies, targets
    train_head.frozen_latents, train_head.query_pass = keep_h, keep_q
    clip = torch.nn.utils.clip_grad_norm_

    def keep_grad(params, *a, **k):
        params = list(params)
        steps[-1]["grad"] = torch.cat([p.grad.reshape(-1).float().cpu() for p in params])
        return clip(params, *a, **k)
    torch.nn.utils.clip_grad_norm_ = keep_grad
    torch.optim.AdamW.step = lambda self, *a, **k: None
    out_dir = os.path.dirname(os.path.abspath(args.out))
    train_head.main(["--backbone", args.backbone, "--steps", str(args.steps), "--save-every", "1000000",
                     "--log-every", "1000000", "--save-dir", os.path.join(out_dir, "gate_heads"), "--run-name", "g"]
                    + (flags or ["--covariates"]))
    torch.save(steps, args.out)
    print(f"{args.out}: {len(steps)} steps", flush=True)


def relative(a, b):
    return float((a - b).norm() / b.norm())


def compare(args):
    a, b = (torch.load(p, weights_only=False) for p in (args.a, args.b))
    out = {k: sum(relative(x[k], y[k]) for x, y in zip(a, b)) / len(a) for k in ("h", "q", "grad")}
    print(json.dumps({"a": args.a, "b": args.b, "steps": len(a), **out}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dump")
    d.add_argument("code")
    d.add_argument("backbone")
    d.add_argument("batches")
    d.add_argument("--dtype", choices=("fp32", "as-trained"), required=True)
    d.add_argument("--steps", type=int, default=3)
    d.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args, flags = p.parse_known_args()
    if args.mode == "dump":
        dump(args, [f for f in flags if f != "--"])
    else:
        compare(args)


if __name__ == "__main__":
    main()
