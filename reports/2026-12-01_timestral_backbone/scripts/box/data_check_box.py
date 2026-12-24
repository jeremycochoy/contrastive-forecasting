"""The data check of a run of cf#513, before the start: the first batches of the loader of the run, from
the Hub with no token.

The loader is the one of train.main: train.parse_args of the flags of the run, then data.step_rows
and data.batches with the seed, the position 0, the window, --covariates and the rules of the values
that are not observed (args.missing) of the run. The code before --window, --covariates or
args.missing (code bbe02011) does not have the argument: the script then leaves it out. The script
saves the first batch, and the mixup of that batch (train.mixup with p = 1, and a stub for the label
embeddings), to a .pt file for data_check_plot.py. It prints the rows of each kind, the labels of
each kind, the share of the rows that are all 0 and that start with a 0 over --batches batches, the
time of the first batch, the rate of the next batches and the count of the range reads of the stream.

With the rules of Timestral (args.missing "timestral"), NaN marks each value that is not observed. A
row is then "all 0" when each of its observed values is 0. The script also prints, for each kind, the
share of the rows that start with a value that is not observed and the share of the values that are
not observed. The .pt file keeps args.missing: data_check_plot.py draws the values that are not
observed in gray.

With --covariates, a batch also has the series id and the role of each row. The script then splits
the real rows into 3 kinds: the target rows, the past covariate rows (role data.ROLE_PAST_COV) and
the padding rows (a negative series id, no value). The count of each kind changes from batch to
batch, thus the script also prints the rows of each kind over the batches. It prints the role counts
of the first batch (data.role_counts, as train.main) and the series of the first batch. The .pt file
also keeps the series ids, the roles and the rows of each kind. train.mixup reads no series id and
no role: a row blends with a partner of any kind, and keeps its own series id and role.

The script removes HF_TOKEN and HUGGING_FACE_HUB_TOKEN, and sets HF_HUB_DISABLE_IMPLICIT_TOKEN, so
that the stream does not send the token of `huggingface-cli login` either.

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
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"   # read before the import of huggingface_hub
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
    later = {k: getattr(args, k) for k in ("window", "covariates", "missing") if hasattr(args, k)}
    missing = getattr(args, "missing", "zeros")
    t0 = time.perf_counter()
    batches = data.batches(args.batch_size, **shares, seed=args.seed, position=0,
                           index=args.data_index, root=args.data_root, channels=args.channels, **later)
    first = next(batches)
    t_first, reads_first = time.perf_counter() - t0, dict(reads)
    covariates = len(first) == 5
    kinds = [(k, rows[k]) for k in ("real", "arma", "composite", "cross") if rows[k]]

    def split(batch):
        """[(kind, row indices)] of a batch. With --covariates, the real rows are 3 kinds."""
        out, start = [], 0
        for k, n in kinds:
            r = torch.arange(start, start + n)
            start += n
            if k == "real" and covariates:
                cov, pad = batch[4][r] == data.ROLE_PAST_COV, batch[3][r] < 0
                out += [("real target", r[~cov & ~pad]), ("real covariate", r[cov]), ("real padding", r[pad])]
            else:
                out.append((k, r))
        return out
    parts = split(first)
    # rows, all 0, start with a 0, start with a value that is not observed, values, values not observed
    zero = {k: [0, 0, 0, 0, 0, 0] for k, _ in parts}

    def count(batch):
        for k, r in split(batch):
            part = batch[0][r, :, 0]
            seen = part.isfinite()
            zero[k][0] += len(r)
            zero[k][1] += int(((torch.where(seen, part, 0.0) == 0).all(dim=1) & seen.any(dim=1)).sum())
            zero[k][2] += int((part[:, 0] == 0).sum())
            zero[k][3] += int((~seen[:, 0]).sum())
            zero[k][4] += part.numel()
            zero[k][5] += int((~seen).sum())
    count(first)
    t1 = time.perf_counter()
    for _ in range(a.batches - 1):
        count(next(batches))
    t_rest = time.perf_counter() - t1
    x, freq, seas = first[:3]
    print(f"batch x {tuple(x.shape)} {x.dtype}, finite {bool(torch.isfinite(x).all())}, rules of the values that are "
          f"not observed: {missing}")
    if covariates:
        ids, roles, real = first[3], first[4], rows["real"]
        print(f"series ids {tuple(ids.shape)} {ids.dtype}, roles {tuple(roles.shape)} {roles.dtype} "
              f"(target {data.ROLE_TARGET}, past covariate {data.ROLE_PAST_COV})")
        c = data.role_counts(ids[:real], roles[:real])
        print(f"first batch: {c['target']} target rows, {c['past_covariate']} past covariate rows, {c['padding']} "
              f"padding rows of the {real} GiftEvalPretrain rows (data.role_counts, as train.main prints it)")
        drawn = ids[:real] >= 0
        size = torch.bincount(ids[:real][drawn])
        cov = set(ids[:real][roles[:real] == data.ROLE_PAST_COV].tolist())
        target = set(ids[:real][drawn & (roles[:real] != data.ROLE_PAST_COV)].tolist())
        print(f"series of the first batch: {len(set(ids.tolist()))} series ids for {len(ids)} rows. The "
              f"{int(drawn.sum())} drawn real rows are {len(size)} draws, {int(size.min())} to {int(size.max())} "
              f"rows each, {len(cov)} with past covariate rows, {len(size) - len(target)} with no target row. "
              f"Each of the {int((~drawn).sum())} padding rows and of the {len(ids) - real} synthetic rows is a "
              f"series of its own")
    for k, r in parts:
        n, f, s = len(r), freq[r], seas[r]
        total, all0, start0, start_nan, values, nan = zero[k]
        rest = f"{all0 / total:.2%} all 0, {start0 / total:.2%} start with a 0" if total else "no row"
        if total and missing == "timestral":
            rest += (f", {start_nan / total:.2%} start with a value that is not observed, "
                     f"{nan / values:.2%} of the values not observed")
        if covariates and k.startswith("real"):
            rest = f"{total:,} rows" + (f", {rest}" if total else "")
        print(f"{k}: {n} rows ({n / args.batch_size:.1%}); frequency ids {sorted(set(f.tolist()))}, "
              f"seasonality ids {sorted(set(s.tolist()))}; over {a.batches} batches {rest}")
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
                                 seasonality_embedding=lambda ids: ids.float()[:, None], missing=missing)
    x_mix = train.mixup(x, freq, seas, stub, 1.0)[0]
    torch.randperm, torch.distributions.Beta = randperm, beta
    print(f"mixup of the first batch: a = {seen['a']:.3f}, finite {bool(torch.isfinite(x_mix).all())}, "
          f"{float((~x_mix.isfinite()).float().mean()):.2%} of the values not observed")
    out = {"x": x, "freq": freq, "seas": seas, "rows": rows, "kinds": kinds, "x_mix": x_mix,
           "idx": seen["idx"], "a": seen["a"], "mixup_p": args.mixup_p,
           "flags": a.flags, "batch_size": args.batch_size, "missing": missing}
    if covariates:
        out.update(series=first[3], role=first[4], parts=[(k, r.tolist()) for k, r in parts])
    torch.save(out, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
