"""The first-batch check of a run of cf#513 on synthetic rows only (run_contrastive_synth_brief.md): the first N batches of
2 runs with the same mix, seed and window are equal, bit for bit. The script reads the FLAGS of the run.env of each run,
and makes the batches with data.batches of the code folder, with the same arguments as train.py at step 0.

    python3 first_batches_equal.py --code <code folder> --env <run.env> --ref-env <run.env> [--n 2] [--out <txt>]
"""
import argparse
import re
import shlex
import sys

import numpy as np


def flags(env):
    """The FLAGS of a run.env, as a list of arguments."""
    found = re.search(r'^FLAGS="([^"]*)"', open(env).read(), re.M)
    if not found:
        raise SystemExit(f"{env}: no FLAGS line")
    return shlex.split(found.group(1))


def first_batches(train, data, env, n):
    """(args, the rows of a step, the first n batches as numpy arrays) of the run of env, as train.py makes them."""
    a = train.parse_args(flags(env))
    shares = dict(mix=a.mix, arma_ratio=a.arma_ratio, composite_ratio=a.composite_ratio,
                  crossfade_ratio=a.crossfade_ratio, triplets=a.triplets)
    rows = data.step_rows(a.batch_size, **shares)
    stream = data.batches(a.batch_size, **shares, seed=a.seed, position=train.seed_position(rows, [0, 0]),
                          index=a.data_index, root=a.data_root, channels=a.channels, window=a.window,
                          covariates=a.covariates)
    out = [[np.asarray(t) for t in next(stream)] for _ in range(n)]
    return a, rows, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--ref-env", required=True)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--out")
    a = p.parse_args()
    sys.path.insert(0, a.code)
    import data
    import train

    args, rows, new = first_batches(train, data, a.env, a.n)
    ref_args, ref_rows, ref = first_batches(train, data, a.ref_env, a.n)
    lines = [f"{args.run_name} and {ref_args.run_name}: the first {a.n} batches (code {a.code.rstrip('/').rsplit('/', 1)[-1]}, "
             f"seed {args.seed} and {ref_args.seed}, window {args.window} and {ref_args.window})",
             f"rows of a step: {rows} and {ref_rows}"]
    same = rows == ref_rows
    for i, (b, r) in enumerate(zip(new, ref)):
        eq = len(b) == len(r) and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(b, r))
        same = same and eq
        lines.append(f"batch {i + 1}: shapes {[x.shape for x in b]}, equal bit for bit: {eq}, mean |value| "
                     f"{float(np.abs(b[0]).mean()):.6f}")
    lines.append("RESULT: " + ("equal" if same else "DIFFERENT"))
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
