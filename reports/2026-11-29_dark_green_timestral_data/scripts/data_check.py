"""Draw the rows of a batch of the run of #489: real rows of the stream, composite rows and
crossfade rows, each of 1,024 values, for a check by a person before the training reads them.

The batch is the first batch of the loader of the run (check_timestral_batch.cf_batches: the
flags, the seed and the position 0 of the training). The real rows come from Hugging Face with no
token, or from a local corpus (--root, --index). The figure shows the values as the trainer gets
them, before the sign flip, the mixup and the normalisation. The left zero padding of a real row
stays in the blends. Each panel gives its row in the batch and its labels (frequency id,
seasonality id). The script also prints, over --batches batches, the share of the rows of each
kind that are all 0 (a blend with an all-0 parent is all 0, #421) and that start with zeros, then
the rate of the batches and the range reads of the stream.

Outputs: plots/data_check.png (the full rows) and plots/data_check_zoom.png (the same rows, 128
values from the middle).
Usage: HF_TOKEN= python3 data_check.py [--code <cf code folder>] [--root <folder> --index <file>]
           [--batches 50] [--out <folder>]
"""
import argparse
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COLUMNS, ROWS_OF_KIND = 6, 2
# {file: the values of a row to draw}
SPANS = {"data_check.png": (0, 1024), "data_check_zoom.png": (448, 576)}
HUES = {"real": "#5f5f5f", "composite": "#257de0", "crossfade": "#1b7837"}


def load_check():
    spec = importlib.util.spec_from_file_location("check_timestral_batch",
                                                  HERE / "check_timestral_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CK = load_check()


def picks():
    """{kind: the rows of the batch to draw}, spread over the rows of the kind."""
    out, start = {}, 0
    for kind, n in CK.KINDS:
        count = COLUMNS * ROWS_OF_KIND
        out[kind], start = [start + i * n // count for i in range(count)], start + n
    return out


def draw(batch, path, span):
    """The figure: 2 lines of panels for each kind, the values ``span`` of each row."""
    x, freq, seas = batch
    fig, axes = plt.subplots(len(CK.KINDS) * ROWS_OF_KIND, COLUMNS, figsize=(3.0 * COLUMNS, 10.5))
    for panel, (kind, row) in enumerate((k, r) for k, rows in picks().items() for r in rows):
        ax = axes[panel // COLUMNS][panel % COLUMNS]
        ax.plot(range(*span), x[row, slice(*span), 0].numpy(), color=HUES[kind], lw=0.8)
        ax.set_title(f"{kind}, row {row} (freq {int(freq[row])}, seas {int(seas[row])})",
                     fontsize=8, color="#191919")
        ax.tick_params(labelsize=7, colors="#5f5f5f")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("One batch of the run: real rows (gray), composite rows (blue) and crossfade rows "
                 f"(green), the values {span[0]} to {span[1]} of 1,024, before the normalisation",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def zero_shares(batches):
    """{kind: (rows, share of all-0 rows, share of rows that start with a 0)}."""
    import torch
    rows = {kind: [] for kind, _ in CK.KINDS}
    for x, _, _ in batches:
        for kind, part in CK.parts(x).items():
            rows[kind].append(part[:, :, 0])
    out = {}
    for kind, parts in rows.items():
        x = torch.cat(parts)
        out[kind] = (len(x), (x == 0).all(dim=1).float().mean().item(),
                     (x[:, 0] == 0).float().mean().item())
    return out


def count_reads():
    """Count the range reads of the stream: {"tries": n, "failed": n}, as they come."""
    from src import gift_pretrain
    counts, read = {"tries": 0, "failed": 0}, gift_pretrain._get_range

    def counted(*args):
        data, error = read(*args)
        counts["tries"] += 1
        counts["failed"] += error is not None
        return data, error
    gift_pretrain._get_range = counted
    return counts


def timed(batches):
    """(the batches, the seconds of each one)."""
    out, seconds = [], []
    start = time.perf_counter()
    for batch in batches:
        out.append(batch)
        seconds.append(time.perf_counter() - start)
        start = time.perf_counter()
    return out, seconds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", default=str(REPO), help="the cf code folder")
    p.add_argument("--root", default=None, help="a local corpus in place of Hugging Face")
    p.add_argument("--index", default=None, help="the record-batch index of the corpus")
    p.add_argument("--batches", type=int, default=50, help="the batches of the shares")
    p.add_argument("--out", type=Path, default=HERE.parent / "plots", help="the folder of the figures")
    a = p.parse_args(argv)
    sys.path.insert(0, a.code)
    reads = count_reads()
    batches = CK.cf_batches(a.root, a.index)
    (batch,), (first,) = timed(itertools.islice(batches, 1))
    opening = dict(reads)
    rest, seconds = timed(itertools.islice(batches, a.batches - 1))
    counts = ", ".join(f"{n} {kind}" for kind, n in CK.KINDS)
    print(f"batch {tuple(batch[0].shape)}: {counts} rows of {batch[0].shape[1]} values")
    for name, span in SPANS.items():
        draw(batch, a.out / name, span)
        print(f"wrote {a.out / name}")
    for kind, (n, zero, start) in zero_shares([batch, *rest]).items():
        print(f"{kind}: {n} rows of {a.batches} batches, {zero:.2%} are all 0, "
              f"{start:.2%} start with a 0")
    print(f"first batch after {first:.0f} s and {opening['tries']} range reads, then {len(rest)} "
          f"batches in {sum(seconds):.0f} s ({len(rest) / sum(seconds):.1f} per s, "
          f"{reads['tries'] - opening['tries']} range reads, {reads['failed']} failed tries)")


if __name__ == "__main__":
    main()
