"""The check of the optimizer states of the saves of a run of cf#513: all values finite (the start record of each
--covariates run, an order of the orchestrator of 2026-12-10).

It runs on the box, in the checkpoints folder of the run. For each optimizer file of the run (or the files given), it
walks every entry and prints each tensor that holds a NaN or an inf value. With --code and the flags of the run, it
names the parameter of each optimizer state: the order of build() of train.py of that code (the order of the
parameter groups of AdamW).

    python3 optimizer_check.py <run> [--files <file> ...] [--code <code folder> --flags "<the flags of train.py>"]
"""
import argparse
import glob
import math
import re
import shlex
import sys


def walk(x, path, out):
    import torch
    if torch.is_tensor(x):
        if x.is_floating_point() and not torch.isfinite(x).all():
            out.append((path, tuple(x.shape), int(torch.isnan(x).sum()), int(torch.isinf(x).sum()), x.numel()))
    elif isinstance(x, dict):
        for k, v in x.items():
            walk(v, path + "/" + str(k), out)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            walk(v, "%s[%d]" % (path, i), out)
    elif isinstance(x, float) and not math.isfinite(x):
        out.append((path, (), int(math.isnan(x)), int(math.isinf(x)), 1))


def names_of(code, flags):
    """The parameter name of each index of the optimizer, from build() of train.py of the code."""
    import torch
    sys.path.insert(0, code)
    import train as T
    args = T.parse_args(shlex.split(flags))
    args.compile = False
    model, opt = T.build(args, torch.device("cpu"))[:2]
    ids = {id(p): n for n, p in model.named_parameters()}
    return [ids[id(p)] for g in opt.param_groups for p in g["params"]]


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--code")
    ap.add_argument("--flags")
    a = ap.parse_args()
    files = a.files or sorted(glob.glob(a.run + "*_optimizer.pth"),
                              key=lambda n: [int(x) for x in re.findall(r"_(\d+)k_", n)] or [0])
    names = names_of(a.code, a.flags) if a.code and a.flags else None
    bad_files = 0
    for f in files:
        s = torch.load(f, map_location="cpu", weights_only=False)
        out = []
        walk(s, "", out)
        bad_files += bool(out)
        states = len(s.get("optimizer_state_dict", {}).get("state", {}))
        print("%s: step %s, %d optimizer states, %d non-finite tensors: %s" % (
            f, s.get("step"), states, len(out), "BAD" if out else "all finite"))
        for path, shape, n_nan, n_inf, n in out:
            m = re.search(r"/state/(\d+)/", path)
            name = (" (%s)" % names[int(m.group(1))]) if names and m and int(m.group(1)) < len(names) else ""
            print("   %s%s shape %s: %d NaN, %d inf of %d" % (path, name, shape, n_nan, n_inf, n))
    print("BAD" if bad_files else "OK")


if __name__ == "__main__":
    main()
