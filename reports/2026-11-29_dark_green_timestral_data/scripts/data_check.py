"""Draw the rows of a batch of the run of #489: real rows of the stream, composite rows and
crossfade rows, each of 1,024 values, for a check by a person before the training reads them.

The batch is the first batch of the loader of the run (check_timestral_batch.cf_batches: the
flags, the seed and the position 0 of the training). The real rows come from Hugging Face with no
token, or from a local corpus (--root, --index). The figure shows the values as the trainer gets
them, before the sign flip, the mixup and the normalisation. The left zero padding of a real row
stays in the blends. Each panel gives its row in the batch and its labels (frequency id,
seasonality id).

Output: plots/data_check.png.
Usage: HF_TOKEN= python3 data_check.py [--code <cf code folder>] [--root <folder> --index <file>]
           [--out <png>]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
COLUMNS, ROWS_OF_KIND = 6, 2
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


def draw(batch, path):
    """The figure: 2 lines of panels for each kind."""
    x, freq, seas = batch
    fig, axes = plt.subplots(len(CK.KINDS) * ROWS_OF_KIND, COLUMNS, figsize=(3.0 * COLUMNS, 10.5))
    for panel, (kind, row) in enumerate((k, r) for k, rows in picks().items() for r in rows):
        ax = axes[panel // COLUMNS][panel % COLUMNS]
        ax.plot(x[row, :, 0].numpy(), color=HUES[kind], lw=0.8)
        ax.set_title(f"{kind}, row {row} (freq {int(freq[row])}, seas {int(seas[row])})",
                     fontsize=8, color="#191919")
        ax.tick_params(labelsize=7, colors="#5f5f5f")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("One batch of the run: real rows (gray), composite rows (blue) and crossfade rows "
                 "(green), 1,024 values each, before the normalisation", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--code", default=str(REPO), help="the cf code folder")
    p.add_argument("--root", default=None, help="a local corpus in place of Hugging Face")
    p.add_argument("--index", default=None, help="the record-batch index of the corpus")
    p.add_argument("--out", type=Path, default=HERE.parent / "plots" / "data_check.png")
    a = p.parse_args(argv)
    sys.path.insert(0, a.code)
    batch = next(CK.cf_batches(a.root, a.index))
    counts = ", ".join(f"{n} {kind}" for kind, n in CK.KINDS)
    print(f"batch {tuple(batch[0].shape)}: {counts} rows of {batch[0].shape[1]} values")
    draw(batch, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
