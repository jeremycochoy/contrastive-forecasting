"""Draw the batch of data_check_box.py (cf#513): the real, composite and crossfade rows of the first
batch of the loader of the run, and the mixup of that batch, at 2 scales.

Each kind has 2 lines of 6 panels, spread over the rows of the kind. A mixup panel shows the blended
row (dark) and its 2 parents (gray): row i and its partner idx[i], with the weight a of the blend.
The values are those of the loader, before the sign flip and the normalisation.
Outputs: <out>/data_check.png (the 1,024 values) and <out>/data_check_zoom.png (values 448 to 576).
    python3 data_check_plot.py <file.pt> <out folder>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

COLUMNS, LINES = 6, 2
SPANS = {"data_check.png": (0, 1024), "data_check_zoom.png": (448, 576)}
# The categorical slots 1 to 3 of the reference palette (validated, all pairs, light mode). Each
# panel title names its kind, so the color is not the only key.
HUES = {"real": "#257de0", "composite": "#f47230", "cross": "#00b894"}
NAMES = {"real": "real", "composite": "composite", "cross": "crossfade", "mixup": "mixup"}
INK, MUTED, PARENT = "#191919", "#666666", "#9c9c9c"


def panels(kinds):
    """[(kind, row)]: 2 lines of 6 rows for each kind, spread over the rows of the kind, then 2
    lines of 6 mixup rows spread over the batch."""
    out, start, total = [], 0, sum(n for _, n in kinds)
    count = COLUMNS * LINES
    for kind, n in kinds:
        out += [(kind, start + i * n // count) for i in range(count)]
        start += n
    return out + [("mixup", i * total // count) for i in range(count)]


def draw(d, path, span):
    order = panels(d["kinds"])
    lines = len(order) // COLUMNS
    fig, axes = plt.subplots(lines, COLUMNS, figsize=(3.0 * COLUMNS, 1.75 * lines))
    x, xm, idx, a = d["x"], d["x_mix"], d["idx"], d["a"]
    t = range(*span)
    for p, (kind, row) in enumerate(order):
        ax = axes[p // COLUMNS][p % COLUMNS]
        if kind == "mixup":
            j = int(idx[row])
            ax.plot(t, x[row, slice(*span), 0].numpy(), color=PARENT, lw=0.8)
            ax.plot(t, x[j, slice(*span), 0].numpy(), color=PARENT, lw=0.8, ls="--")
            ax.plot(t, xm[row, slice(*span), 0].numpy(), color=INK, lw=1.0)
            title = f"mixup, row {row} + row {j} (a {a:.2f})"
        else:
            ax.plot(t, x[row, slice(*span), 0].numpy(), color=HUES[kind], lw=1.0)
            title = f"{NAMES[kind]}, row {row} (freq {int(d['freq'][row])}, seas {int(d['seas'][row])})"
        ax.set_title(title, fontsize=8, color=INK)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.grid(color="#e6e6e6", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
    rows = ", ".join(f"{n} {NAMES[k]}" for k, n in d["kinds"])
    fig.suptitle(f"The first batch of the loader of the run ({rows} rows, batch {d['batch_size']}), values "
                 f"{span[0]} to {span[1]} of 1,024, before the sign flip and the normalisation. Mixup panels: "
                 f"the blend (dark), row i (gray) and its partner (gray, dashed). The training blends a batch "
                 f"with the probability {d['mixup_p']}.", fontsize=9, color=INK, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    d = torch.load(sys.argv[1], weights_only=False)
    for name, span in SPANS.items():
        draw(d, Path(sys.argv[2]) / name, span)


if __name__ == "__main__":
    main()
