"""Compare the batches of the cf mix (#489) with the batches of Timestral, bit for bit.

The batches of Timestral come from ``make_loader`` of timestral-reproduction (the mix of
its composite run: 80 % real rows, 10 % composite rows, 10 % crossfade rows). The batches
of cf come from the loader of train.py with the flags of the run of #489. The 2 loaders get
the same seed, the same window (1,024 values) and the same corpus (the corpus of
tests/test_419_gift_pretrain.py, with no read of the Hub). The mixup is off: cf makes it
in the trainer, after the batch, as before.

The script compares the values of the real rows, of the composite rows and of the
crossfade rows. The labels have no Timestral value (Timestral has no label): the script
prints those of the composite rows and of the crossfade rows of cf.

Usage:
    git -C /home/jupyter/timestral-reproduction archive 76e52d6 timestral_repro | tar -x -C <folder>
    python3 check_timestral_batch.py --timestral <folder> --code <cf code folder> [--batches 5]
"""
import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SEED, BATCH, WINDOW = 20260520, 256, 1024
KINDS = [("real", 204), ("composite", 26), ("crossfade", 26)]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def local_corpus(folder):
    """(root, index file) of the corpus of the #419 tests."""
    tests = load_module(REPO / "tests" / "test_419_gift_pretrain.py", "t419")
    root = folder / "corpus"
    root.mkdir()
    _, index, _ = tests.build_corpus(root)
    return str(root), str(tests.write_index(folder, index))


def timestral_batches(root, index_file):
    """The batches of the mix of the Timestral composite run."""
    from timestral_repro.cf.gift_pretrain import load_index
    from timestral_repro.data import make_loader
    loader = make_loader(BATCH, WINDOW, SEED, gift_only=False, index=load_index(index_file),
                         root=root, composite_frac=0.1, crossfade_frac=0.1)
    return (x for x, _, _ in loader)


def cf_batches(root, index_file):
    """The batches of train.py with the data flags of the run, at the position 0."""
    from src.dataloader import create_mixed_composite_dataloader
    from src.gift_pretrain import stream_factory
    return iter(create_mixed_composite_dataloader(
        repo_id=None, batch_size=BATCH, C=1, mix_ratio=0.1, crossfade_ratio=0.1, T_raw=4096,
        seed=[SEED + 10_000, 0], emit_freq_ids=True, zero_padding=True,
        real_rows=stream_factory([SEED, 0], 1, "v2", index_file, root)))


def parts(x):
    """{kind: the rows of the kind} of a batch."""
    out, start = {}, 0
    for kind, n in KINDS:
        out[kind], start = x[start:start + n], start + n
    return out


def compare(step, cf, timestral):
    """Print the comparison of one batch. Returns True when all the values are equal."""
    import torch
    x, freq, seas = cf
    assert x.shape == timestral.shape == (BATCH, WINDOW, 1), (x.shape, timestral.shape)
    mine, theirs = parts(x), parts(timestral)
    same = {kind: torch.equal(mine[kind], theirs[kind]) for kind, _ in KINDS}
    print(f"batch {step}: " + ", ".join(
        f"{n} {kind} rows {'EQUAL' if same[kind] else 'DIFFERENT'}" for kind, n in KINDS))
    print(f"  composite labels: freq {freq[204:230].tolist()}, seas {seas[204:230].tolist()}")
    print(f"  crossfade labels: freq {set(freq[230:].tolist())}, seas {set(seas[230:].tolist())}")
    return all(same.values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--timestral", required=True, help="the folder of the git archive of 76e52d6")
    p.add_argument("--code", default=str(REPO), help="the cf code folder")
    p.add_argument("--batches", type=int, default=5)
    a = p.parse_args(argv)
    sys.path[:0] = [a.code, a.timestral]
    import src.dataloader  # before the tests, which add their own repository to the path
    import timestral_repro
    print(f"cf code: {Path(src.dataloader.__file__).parents[1]}, "
          f"Timestral code: {Path(timestral_repro.__file__).parents[1]}")
    with tempfile.TemporaryDirectory() as tmp:
        corpus = local_corpus(Path(tmp))
        pairs = zip(cf_batches(*corpus), timestral_batches(*corpus))
        same = [compare(i, *next(pairs)) for i in range(1, a.batches + 1)]
    print(f"{sum(same)} of {len(same)} batches EQUAL bit for bit "
          f"(seed {SEED}, batch {BATCH}, window {WINDOW})")
    return 0 if all(same) else 1


if __name__ == "__main__":
    sys.exit(main())
