"""Draw the batch of data_check_box.py (cf#513): the rows of each kind of the first batch of the loader
of a run, and the mixup of that batch.

Each kind has 2 lines of 6 panels, spread over the rows of the kind. A kind with less than 12 rows
shows each of its rows once. A mixup panel shows the blended row (dark) and its 2 parents (gray):
row i and its partner idx[i], with the weight a of the blend. A gray line under the title of the
figure gives the key of the mixup panels. Each panel shows all the values of its
row, those of the loader, before the sign flip and the normalisation. A title has "(all 0)" when
each observed value of its row is 0 (channel 0): after the row number, or at the end of the title of a
mixup panel, for the blended row.
The .pt file of a run with the rules of Timestral ("missing" "timestral", code bbe02011 on) has NaN for
each value that is not observed. A gray band marks these values (for a mixup panel: those of the blended
row), and the title gives their share of the row.
The .pt file of a run with --covariates has the roles of the rows: the figure then shows the real
target rows and the past covariate rows as 2 kinds, with the series id of each, so that a reader can
match a covariate to its target. It does not show the padding rows (no value).
Output: <out>/data_check.png (the .pt of run 1, window 1,024, no --covariates),
<out>/data_check_w8192_d192h8.png (the .pt of --covariates, the loader of the 3 width-192 runs with 6 + 6
layers at window 8,192), <out>/data_check_w32768_p32.png (the .pt of --covariates and the rules of
Timestral, the loader of the 2 window-32,768 runs at patch 32, code c74fa6a4), or
<out>/data_check_w8192_p16.png (the .pt of --covariates and the rules of Timestral at window 8,192, the loader of
the 2 window-8,192 runs with 8 + 8 layers, code c74fa6a4). The window of the .pt (the length of its rows) is part
of the key of the figure, so that a batch of one window does not overwrite the figure of another window.
    python3 data_check_plot.py <file.pt> <out folder>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

COLUMNS, LINES = 6, 2
# The figure of each .pt (file name, suptitle), by (the .pt has the roles of the rows (--covariates), the rules
# of the values that are not observed, the window).
FIGURES = {(False, "zeros", 1024): ("data_check.png",
                                    "First batch of the window-1,024 loader (L_align, horizons 1 to 4), by row type"),
           (True, "zeros", 8192): ("data_check_w8192_d192h8.png",
                                   "First batch of the loader of the 3 width-192 runs with 6 + 6 layers at window 8,192 "
                                   "(covariates, our rules: forward-filled values are real values, each leading 0 is "
                                   "padding), by row type"),
           (True, "timestral", 32768): ("data_check_w32768_p32.png",
                                        "First batch of the loader of our 2 window-32,768 runs at patch 32 and width 192 (covariates, "
                                        "the rules of Timestral), by row type · gray band: not observed"),
           (True, "timestral", 8192): ("data_check_w8192_p16.png",
                                       "First batch of the loader of our 2 window-8,192 runs with 8 + 8 layers "
                                       "(covariates, the rules of Timestral), by row type · gray band: not observed")}
# The categorical slots 1, 8, 7, 2 and 3 of the reference palette. In the order of the lines of the
# figure, each 2 adjacent kinds pass the CVD and normal-vision checks of the validator (light mode).
# Slots 1 to 3 also pass on all pairs. Each panel title names its kind, so the color is not the only key.
HUES = {"real": "#257de0", "real target": "#257de0", "real covariate": "#ec4647", "arma": "#6a4ce2",
        "composite": "#f47230", "cross": "#00b894"}
NAMES = {"real": "real", "real target": "real target", "real covariate": "covariate", "arma": "ARMA",
         "composite": "composite", "cross": "crossfade", "mixup": "mixup"}
INK, MUTED, PARENT, UNSEEN = "#191919", "#666666", "#9c9c9c", "#d9d9d9"
TITLE_BAND = 0.5    # inches above the panels, for the suptitle and the key of the mixup panels
# The key of the mixup panels (train.mixup: x_mix = a * x + (1 - a) * x[idx]). With our rules ("missing"
# "zeros"), train.mixup also sets the longer left padding of the 2 rows to 0 (model.zero_union_padding).
MIXUP_KEY = ("mixup panel: the blend a × row i + (1 − a) × row j (dark line{}), row i (gray line), "
             "row j (gray dashed line)")
ZERO_PADDING = ", 0 in the longer left padding of the 2 rows"


def panels(d):
    """[(kind, row) or None]: 2 lines of 6 rows for each kind, spread over the rows of the kind (each
    row once for a kind with less than 12 rows), then 2 lines of 6 mixup rows spread over the batch.
    Each kind starts a line. None fills the rest of its last line."""
    parts = d.get("parts")
    if parts is None:   # no --covariates: the kinds are blocks of rows, in the order of the batch
        parts, start = [], 0
        for kind, n in d["kinds"]:
            parts.append((kind, list(range(start, start + n))))
            start += n
    total = sum(n for _, n in d["kinds"])
    count, out = COLUMNS * LINES, []
    for kind, rows in [(k, r) for k, r in parts if k != "real padding"] + [("mixup", list(range(total)))]:
        n = len(rows)
        picked = rows if n <= count else [rows[i * n // count] for i in range(count)]
        out += [(kind, row) for row in picked] + [None] * (-len(picked) % COLUMNS)
    return out


def flat(values, row):
    """The mark of a row with each observed value 0 (channel 0)."""
    v = values[row, :, 0]
    seen = v.isfinite()
    return " (all 0)" if bool(seen.any() and (v[seen] == 0).all()) else ""


def unseen(ax, values, row):
    """A gray band over each run of values that are not observed (NaN, channel 0) of a row. Returns the
    share of these values in the row as a new line of the title, or "" when each value is observed."""
    gap = (~values[row, :, 0].isfinite()).numpy().astype(int)
    if not gap.any():
        return ""
    edge = list(np.flatnonzero(np.diff([0, *gap, 0])))
    spans = [(a, b - a) for a, b in zip(edge[::2], edge[1::2])]
    ax.broken_barh(spans, (0, 1), transform=ax.get_xaxis_transform(), facecolor=UNSEEN, edgecolor="none",
                   zorder=0)
    share = 100 * gap.mean()
    text = "< 0.1" if share < 0.1 else "> 99.9" if share > 99.9 else f"{share:.1f}"
    return f"\n{text} % not observed"


def draw(d, path, suptitle):
    order = panels(d)
    lines = len(order) // COLUMNS
    fig, axes = plt.subplots(lines, COLUMNS, figsize=(3.0 * COLUMNS, 1.75 * lines))
    x, xm, idx, a = d["x"], d["x_mix"], d["idx"], d["a"]
    t = range(x.shape[1])
    for p, panel in enumerate(order):
        ax = axes[p // COLUMNS][p % COLUMNS]
        if panel is None:
            ax.axis("off")
            continue
        kind, row = panel
        if kind == "mixup":
            j = int(idx[row])
            ax.plot(t, x[row, :, 0].numpy(), color=PARENT, lw=0.8)
            ax.plot(t, x[j, :, 0].numpy(), color=PARENT, lw=0.8, ls="--")
            ax.plot(t, xm[row, :, 0].numpy(), color=INK, lw=1.0)
            title = f"mixup, row {row} + row {j} (a {a:.2f}){flat(xm, row)}{unseen(ax, xm, row)}"
        else:
            ax.plot(t, x[row, :, 0].numpy(), color=HUES[kind], lw=1.0)
            series = f", series {int(d['series'][row])}" if kind.startswith("real ") else ""
            title = (f"{NAMES[kind]}, row {row}{flat(x, row)}{series}\n"
                     f"frequency id {int(d['freq'][row])}, seasonality id {int(d['seas'][row])}"
                     f"{unseen(ax, x, row)}")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.grid(color="#e6e6e6", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
    h = fig.get_figheight()
    fig.suptitle(suptitle, x=0.01, y=1 - 0.12 / h, ha="left", va="top", color=INK, fontsize=12)
    key = MIXUP_KEY.format(ZERO_PADDING if d.get("missing", "zeros") == "zeros" else "")
    fig.text(0.01, 1 - 0.42 / h, key, ha="left", va="top", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - TITLE_BAND / h))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    d = torch.load(sys.argv[1], weights_only=False)
    name, suptitle = FIGURES[(d.get("role") is not None, d.get("missing", "zeros"), d["x"].shape[1])]
    draw(d, Path(sys.argv[2]) / name, suptitle)


if __name__ == "__main__":
    main()
