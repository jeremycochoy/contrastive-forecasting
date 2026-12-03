"""The data check of a run of cf#513, on the box, before the start: the first batches of the loader of
the run, from the Hub with no token.

The loader is the one of train.main: train.parse_args of the flags of the run, then data.step_rows
and data.batches with the seed and the position 0 of the training. The script saves the first batch,
and the mixup of that batch (train.mixup with p = 1, and a stub for the label embeddings), to a .pt
file for data_check_plot.py. It prints the rows of each kind, the labels of each kind, the share of
the rows that are all 0 and that start with a 0 over --batches batches, the time of the first batch,
the rate of the next batches and the count of the range reads of the stream.

The mixup of the training reads the batch after the sign flip, on the GPU: the figure shows the same
blend on the loader batch. The share of the steps with a mixup comes from the column mixup_applied
of the losses CSV of the run.
    HF_TOKEN= python3 data_check_box.py --code <code folder> --out <file.pt> [--batches 300] -- <flags>
"""
import argparse
import os
import sys
import time
import types


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", required=True, help="the code folder of the run")
    p.add_argument("--out", required=True, help="the .pt file for data_check_plot.py")
    p.add_argument("--batches", type=int, default=300)
    p.add_argument("flags", nargs=argparse.REMAINDER, help="-- then the flags of the run")
    a = p.parse_args()
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    sys.path.insert(0, a.code)
    import torch
    import data
    import train
    args = train.parse_args([f for f in a.flags if f != "--"])
    reads = {"n": 0, "bytes": 0}
    fetch = data.fetch

    def counted(path, start, end, revision, root):
        out = fetch(path, start, end, revision, root)
        reads["n"] += 1
        reads["bytes"] += len(out)
        return out
    data.fetch = counted
    shares = dict(mix=args.mix, arma_ratio=args.arma_ratio, composite_ratio=args.composite_ratio,
                  crossfade_ratio=args.crossfade_ratio, triplets=args.triplets)
    rows = data.step_rows(args.batch_size, **shares)
    print(f"flags {' '.join(a.flags[1:] if a.flags[:1] == ['--'] else a.flags)}")
    print(f"mix {args.mix}, batch {args.batch_size}, seed {args.seed}, mixup p {args.mixup_p}: rows of a step {rows}")
    t0 = time.perf_counter()
    batches = data.batches(args.batch_size, **shares, seed=args.seed, position=0,
                           index=args.data_index, root=args.data_root, channels=args.channels)
    first = next(batches)
    t_first, reads_first = time.perf_counter() - t0, dict(reads)
    kinds = [(k, rows[k]) for k in ("real", "arma", "composite", "cross") if rows[k]]
    zero = {k: [0, 0, 0] for k, _ in kinds}   # rows, all 0, start with a 0

    def count(x):
        start = 0
        for k, n in kinds:
            part = x[start:start + n, :, 0]
            zero[k][0] += n
            zero[k][1] += int((part == 0).all(dim=1).sum())
            zero[k][2] += int((part[:, 0] == 0).sum())
            start += n
    count(first[0])
    t1 = time.perf_counter()
    for _ in range(a.batches - 1):
        count(next(batches)[0])
    t_rest = time.perf_counter() - t1
    x, freq, seas = first
    print(f"batch x {tuple(x.shape)} {x.dtype}, finite {bool(torch.isfinite(x).all())}")
    start = 0
    for k, n in kinds:
        f, s = freq[start:start + n], seas[start:start + n]
        print(f"{k}: {n} rows ({n / args.batch_size:.1%}); frequency ids {sorted(set(f.tolist()))}, "
              f"seasonality ids {sorted(set(s.tolist()))}; over {a.batches} batches {zero[k][1] / zero[k][0]:.2%} "
              f"all 0, {zero[k][2] / zero[k][0]:.2%} start with a 0")
        start += n
    print(f"first batch after {t_first:.1f} s ({reads_first['n']} range reads, {reads_first['bytes'] / 1e6:.0f} MB), "
          f"then {a.batches - 1} batches in {t_rest:.1f} s ({(a.batches - 1) / t_rest:.1f} per s), "
          f"{reads['n'] - reads_first['n']} more range reads ({(reads['bytes'] - reads_first['bytes']) / 1e6:.0f} MB)")
    torch.manual_seed(args.seed)
    seen = {}
    randperm, beta = torch.randperm, torch.distributions.Beta

    def recorded_randperm(*args_, **kw):
        seen["idx"] = randperm(*args_, **kw)
        return seen["idx"]

    class RecordedBeta(beta):
        def sample(self, *args_, **kw):
            seen["a"] = float(super().sample(*args_, **kw))
            return torch.tensor(seen["a"])
    torch.randperm, torch.distributions.Beta = recorded_randperm, RecordedBeta
    stub = types.SimpleNamespace(freq_embedding=lambda ids: ids.float()[:, None],
                                 seasonality_embedding=lambda ids: ids.float()[:, None])
    x_mix = train.mixup(x, freq, seas, stub, 1.0)[0]
    torch.randperm, torch.distributions.Beta = randperm, beta
    print(f"mixup of the first batch: a = {seen['a']:.3f}, finite {bool(torch.isfinite(x_mix).all())}")
    torch.save({"x": x, "freq": freq, "seas": seas, "rows": rows, "kinds": kinds, "x_mix": x_mix,
                "idx": seen["idx"], "a": seen["a"], "mixup_p": args.mixup_p,
                "flags": a.flags, "batch_size": args.batch_size}, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
