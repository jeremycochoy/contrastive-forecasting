"""Draw plots/query_tokens.png: the query tokens of Timestral, at test time and in the 2 attention masks.

    CHROME=<path of a headless Chrome> python3 plot_query_tokens.py

`time_mask` gives the mask of `build_forecast_time_mask` (package `timestral` at a534bdbd) at test time, and the mask of
Figure 5 of the Timestral report (arXiv 2610.37585) in training. The series and its forecast are a drawing.
"""
from pathlib import Path

import numpy as np

from svgkit import GHOST, INK, MUTED, Svg

OUT = Path(__file__).resolve().parents[1] / "plots" / "query_tokens.png"
WIDTH, X0, PATCH = 2000, 300, 196                  # the figure width, the x of patch 0, the width of a patch
BLUE, PINK, GREY, ORANGE = "#A2D6F3", "#E3B5CF", "#E2E2E2", "#F1CA73"
READS = {"cc": "#6FB3E0", "qc": "#EFA53C", "qq": "#C86FA5"}
DARK_BLUE, DARK_PINK = "#1F5E8C", "#8E2F67"

svg = Svg(WIDTH)


def mid_x(patch):
    return X0 + (patch + 0.5) * PATCH


def side_label(y, title, sub=None):
    svg.text(40, y, title, 25, True, anchor="start", max_width=250)
    if sub:
        svg.text(40, y + 28, sub, 21, anchor="start", color=MUTED, max_width=250)


def example_series():
    """A drawing: 7 patches of 32 values, with noise, and the same series with no noise."""
    t = np.arange(7 * 32)
    clean = 0.62 * np.sin(2 * np.pi * t / 48) + 0.22 * np.sin(2 * np.pi * t / 16 + 1) + 0.002 * t - 0.25
    return t, clean, clean + 0.09 * np.random.default_rng(3).standard_normal(len(t))


def points(steps, values, y_mid, scale=48):
    return [(round(X0 + a * PATCH / 32, 1), round(y_mid - scale * v, 1)) for a, v in zip(steps, values)]


def patch_frames(y, h, first, last, fill, dash=None):
    for patch in range(first, last):
        svg.rect(X0 + patch * PATCH + 3, y, PATCH - 6, h, fill, "#B9B9B9", rx=6, sw=1.4, dash=dash, layer="bg")


def draw_values(y):
    for patch in range(7):
        svg.text(mid_x(patch), y - 12, f"patch {patch}", 23, color=MUTED)
    side_label(y + 60, "Values", "example, 32 per patch")
    patch_frames(y, 120, 0, 4, "#FFFFFF")
    patch_frames(y, 120, 4, 7, "#FAFAFA", dash="7 6")
    t, _, series = example_series()
    svg.line(points(t[:128], series[:128], y + 60), INK, 2.6, layer="text")
    for patch in (4, 5, 6):
        svg.text(mid_x(patch), y + 68, "unknown", 23, color=GHOST, italic=True)


def draw_tokens(y, values_bottom):
    """The input tokens: a token of the values for each context patch, and the copies of the query."""
    svg.text(40, y - 48, "patch embedding", 23, color=MUTED, anchor="start")
    side_label(y + 32, "Input tokens", "192 numbers each")
    for patch in range(7):
        known = patch < 4
        svg.rect(mid_x(patch) - 72, y, 144, 66, BLUE if known else PINK)
        svg.text(mid_x(patch), y + 43, f"v{patch}" if known else "q", 30, True)
        svg.line([(mid_x(patch), values_bottom if known else y - 42), (mid_x(patch), y - 2)], head=True)
    svg.box(1716, y - 84, 250, 96, PINK, "q", "one learned vector", size=30, sub_size=23)
    svg.line([(1716, y - 42), (mid_x(4), y - 42), (mid_x(4), y - 2)], head=True)
    svg.text(mid_x(5), y - 58, "3 copies of the same vector", 24, color=MUTED)


def draw_transformer(y_position, y):
    side_label(y_position, "RoPE position")
    for k, line in enumerate(("the only difference", "between the 3 queries")):
        svg.text(1716, y_position + 28 * k, line, 23, anchor="start", color=MUTED)
    side_label(y + 52, "Transformer")
    svg.rect(X0, y, 7 * PATCH, 116, ORANGE, rx=14)
    svg.text(X0 + 3.5 * PATCH, y + 48, "the 8 blocks: one sequence, the same weights for v and q", 30, True)
    svg.text(X0 + 3.5 * PATCH, y + 88, "q reads every v, and the queries before it. v never reads q.", 26)
    for patch in range(7):
        svg.text(mid_x(patch), y_position, str(patch), 27, True)
        svg.line([(mid_x(patch), y_position - 38), (mid_x(patch), y_position - 26)])
        svg.line([(mid_x(patch), y_position + 12), (mid_x(patch), y - 2)], head=True)


def draw_forecast(y_head, y):
    side_label(y_head + 36, "Output")
    svg.rect(X0 + 6, y_head + 6, 4 * PATCH - 12, 56, "none", GHOST, dash="7 6", sw=1.6)
    svg.text(X0 + 2 * PATCH, y_head + 42, "no output, no loss", 25, color=GHOST, italic=True)
    side_label(y + 56, "Forecast", "drawing, 21 quantiles")
    for patch in (4, 5, 6):
        svg.line([(mid_x(patch), y_head - 44), (mid_x(patch), y_head - 2)], head=True)
        svg.rect(mid_x(patch) - 82, y_head, 164, 66, GREY)
        svg.text(mid_x(patch), y_head + 42, "head", 27, True)
        svg.line([(mid_x(patch), y_head + 66), (mid_x(patch), y - 2)], head=True)
    patch_frames(y, 130, 0, 7, "#FFFFFF")
    t, clean, series = example_series()
    svg.line(points(t[:128], series[:128], y + 66), "#B4B4B4", 2, layer="text")
    ahead, median = t[128:], clean[128:]
    spread = 0.10 + 0.42 * np.sqrt((ahead - 127) / 96)
    for width, color in ((1.0, "#F3DDEA"), (0.45, PINK)):
        svg.area(points(ahead, median + width * spread, y + 66) + points(ahead, median - width * spread, y + 66)[::-1], color)
    svg.line(points(ahead, median, y + 66), DARK_PINK, 3.2, layer="text")
    for k, line in enumerate(("1 query =", "1 patch of 32 values")):
        svg.text(1716, y + 60 + 28 * k, line, 23, anchor="start", color=MUTED)


def time_mask(n_context, blocks):
    """1 where the token of the row reads the token of the column. The context tokens come first, then the queries of
    each forecast block of `blocks`, a list of patches."""
    size = n_context + sum(map(len, blocks))
    mask = np.zeros((size, size), dtype=int)
    mask[:n_context, :n_context] = np.tri(n_context, dtype=int)
    first = n_context
    for block in blocks:
        last = first + len(block)
        mask[first:last, :block[0]] = 1                                    # the context before the block
        mask[first:last, first:last] = np.tri(len(block), dtype=int)       # the queries of the block, up to itself
        first = last
    return mask.tolist()


def draw_mask(x0, y0, cell, mask, n_context, names):
    """A row is the token that reads, a column is the token that it reads."""
    n, split = len(mask), n_context * cell
    for i, row in enumerate(mask):
        for j, reads in enumerate(row):
            kind = "cc" if i < n_context else "qc" if j < n_context else "qq"
            svg.rect(x0 + j * cell, y0 + i * cell, cell, cell, READS[kind] if reads else "#FFFFFF", "#CFCFCF", rx=0, sw=1.2)
        color = DARK_BLUE if i < n_context else DARK_PINK
        svg.text(x0 - 12, y0 + (i + 0.5) * cell + 8, names[i], 23, True, anchor="end", color=color)
        svg.text(x0 + (i + 0.5) * cell, y0 - 12, names[i], 23, True, color=color)
    svg.rect(x0, y0, n * cell, n * cell, "none", rx=0, sw=2.4, layer="text")
    svg.line([(x0 + split, y0), (x0 + split, y0 + n * cell)], sw=2.4, layer="text")
    svg.line([(x0, y0 + split), (x0 + n * cell, y0 + split)], sw=2.4, layer="text")


def draw_mask_legend(y):
    svg.text(40, y, "Who reads whom: a row reads the coloured columns", 34, True, anchor="start")
    x = 40
    for kind, name in (("cc", "context reads context"), ("qc", "query reads context"),
                       ("qq", "query reads the queries of its block")):
        svg.rect(x, y + 28, 40, 30, READS[kind], rx=4)
        svg.text(x + 52, y + 51, name, 24, anchor="start")
        x += 98 + 12 * len(name)


def draw_test_mask(x, y, cell, mask):
    svg.text(x + 3.5 * cell, y - 48, "Test", 28, True)
    draw_mask(x, y, cell, mask, 4, ["v0", "v1", "v2", "v3", "q4", "q5", "q6"])
    for dy, line in ((50, "q4, q5, q6 are the 3 copies of q,"), (80, "at the positions 4, 5 and 6."),
                     (140, "In training, a row of 8,192"), (170, "values has 256 v and 256 q.")):
        svg.text(x, y + 7 * cell + dy, line, 24, anchor="start", color=MUTED)


def draw_train_mask(x, y, cell, mask):
    svg.text(x + 7 * cell, y - 48, "Training: random blocks of 1 to 32 patches cover the window", 28, True)
    draw_mask(x, y, cell, mask, 7, [f"v{p}" for p in range(7)] + [f"q{p}" for p in range(7)])
    x = x + 14 * cell + 16
    for dy, line, color in ((0, "each patch has 2 tokens:", INK), (34, "v = its real values", DARK_BLUE),
                            (68, "q = the place of its forecast", DARK_PINK)):
        svg.text(x + 4, y + 3.2 * cell + dy, line, 25, color == INK, anchor="start", color=color)
    svg.text(x + 28, y + 7.5 * cell + 8, "not used: no context before patch 0", 22, anchor="start", color=MUTED)
    for first, last, title, reads in ((8, 9, "block 1: reads v0", None), (9, 11, "block 2", "reads v0, v1"),
                                      (11, 14, "block 3", "reads v0 to v3")):
        top, bottom, mid = y + first * cell + 3, y + last * cell - 3, y + (first + last) * cell / 2
        svg.line([(x, top), (x + 14, top), (x + 14, bottom), (x, bottom)], DARK_PINK, 2.6)
        svg.text(x + 28, mid - 4 if reads else mid + 8, title, 24, True, anchor="start", color=DARK_PINK)
        if reads:
            svg.text(x + 28, mid + 24, reads, 23, anchor="start", color=DARK_PINK)


def main():
    svg.text(40, 50, "Test: 3 queries give 3 patches in one pass", 34, True, anchor="start")
    draw_values(116)
    draw_tokens(348, 238)
    draw_transformer(452, 498)
    draw_forecast(658, 762)
    draw_mask_legend(1002)
    draw_test_mask(130, 1162, 58, time_mask(4, [[4, 5, 6]]))
    draw_train_mask(820, 1162, 46, time_mask(7, [[0], [1], [2, 3], [4, 5, 6]]))
    svg.render(1846, OUT)


if __name__ == "__main__":
    main()
