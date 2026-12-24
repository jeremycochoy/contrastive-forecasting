"""The scores at 80k of our 3 window-32,768 runs with forecast blocks of up to 1,024 values against 8 runs.

    python3 plot_block1024_80k.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/block1024_80k.png and prints the tables `w32768_block1024_80k` and `w32768_l8_block1024_80k` of
details.json.

The 3 runs (results/<run>/start_record.txt):
- the width-256 run with forecast blocks of up to 1,024 values
  (timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k): the FLAGS of the window-32,768 run at
  patch 16 with --width 256 and --forecast-block 64
- the 8 + 8-layer window-32,768 run (timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k):
  the FLAGS of the 8 + 8-layer window-8,192 run at patch 16 with --window 32768, --batch-size 64 and --forecast-block 64
- the patch-32 run with forecast blocks of up to 1,024 values
  (timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k): the FLAGS of the width-256 run with
  forecast blocks of up to 1,024 values, with --patch 32 --forecast-block 32 in place of --patch 16 --forecast-block 64
The 8 other runs:
- the 3 earlier window-32,768 runs with no L_rep: patch 16 and width 192, patch 32 and width 256, patch 32 and
  width 192
- the 3 window-8,192 runs at patch 16: the 8 + 8-layer run (our best window-8,192 run) and the 2 runs with 6 + 6 layers
- the 2 Timestral runs at window 32,768: moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3
Each score: step 80,000, the context of 8,192 values, all 97 configurations. Our runs: B4 with the Timestral decode,
the row `ts_c8192` at window 32,768 and the row `ts` at window 8,192 of results/<run>/scores.csv. The Timestral runs:
their own scores, the term all of results/timestral_moirai_cov8h_d2z_32k*_terms.csv. The rows of the figure: in the
order of GM-MASE, the lowest on top, the same order in both panels. The band: our best window-8,192 run ± one noise
threshold (0.0186 GM-MASE, 0.0105 GM-CRPS). The hues and the markers: those of plots/scores_p32.png.
The first line of the name of one of our runs: its code name and its tag (legend_name of plot_scores_p32.py). The name
has the hue of the marker of its run. If this hue has a contrast of less than 3:1 on white, the name has a darker
shade of this hue (TEXT_HUE).
The names of the newest generation in the figure (GENERATIONS, in time order) are bold. The names of the Timestral
runs are black. The legend under the panels gives the generations, with the code names.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import plot_scores_p32 as P  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

OUT = P.EXP / "plots" / "block1024_80k.png"
STOP = 80
NAMES = {  # line 1: the window, the layers, the patch and the width. Line 2: L_rep and the forecast blocks.
    P.BLOCK.run: "Ours · window 32,768 · 6 + 6 layers · patch 16 · width 256\nno L_rep · forecast blocks of up to 1,024 values",
    P.FB32.run: "Ours · window 32,768 · 6 + 6 layers · patch 32 · width 256\nno L_rep · forecast blocks of up to 1,024 values",
    P.L8.run: "Ours · window 32,768 · 8 + 8 layers · patch 16 · width 192\n"
              "L_rep 1, positive pair removed · forecast blocks of up to 1,024 values",
    P.P16.run: "Ours · window 32,768 · 6 + 6 layers · patch 16 · width 192\nno L_rep",
    P.W256.run: "Ours · window 32,768 · 6 + 6 layers · patch 32 · width 256\nno L_rep",
    P.W32[0].run: "Ours · window 32,768 · 6 + 6 layers · patch 32 · width 192\nno L_rep",
    P.W8[0].run: "Ours · window 8,192 · 8 + 8 layers · patch 16 · width 192\nL_rep 1, positive pair removed",
    P.W8[1].run: "Ours · window 8,192 · 6 + 6 layers · patch 16 · width 192\nL_rep 1, positive pair removed",
    P.W8[2].run: "Ours · window 8,192 · 6 + 6 layers · patch 16 · width 192\nno L_rep",
    P.TS32.stem: "Timestral moirai_cov8h_d2z_32k · window 32,768\nno convolution",
    P.C32.stem: "Timestral moirai_cov8h_d2z_32k_conv3 · window 32,768\nconvolution of kernel 3",
}
OURS = [P.BLOCK, P.L8, P.FB32, P.P16, P.W256, P.W32[0], P.W8[0], P.W8[1], P.W8[2]]
TIMESTRAL = [P.TS32, P.C32]
BEST = P.W8[0]  # our best window-8,192 run: the lowest GM-MASE of our window-8,192 runs at 80k, context 8,192
SHARED = ("All our runs: L_align · the EMA ramp 0.99995 to 1 · from scratch · D2Z over 80,000 steps · a D2Z 15k head · "
          "B4 score with the Timestral decode · batch 64 at window 32,768, batch 256 at window 8,192\n"
          "Forecast blocks in training: our runs, up to 1/8 of the window (1,024 values at window 8,192, 4,096 values "
          "at window 32,768) if the name gives no other limit · the Timestral runs, up to 1,024 values")
BAND = ("band: our best window-8,192 run (8 + 8 layers, patch 16) ± noise threshold (the largest score gap between "
        "2 seeds of our width-320 backbone at the stops 50k to 166k)")
GENERATIONS = [  # (facts, runs), in time order: the bold names and the legend under the panels
    ("window 8,192", [P.W8[0].run, P.W8[1].run, P.W8[2].run]),
    ("window 32,768, incorrect 4k forecast blocks", [P.W32[0].run, P.P16.run, P.W256.run]),
    ("window 32,768, forecast blocks of up to 1,024 values, patch 16", [P.BLOCK.run, P.L8.run]),
    ("window 32,768, forecast blocks of up to 1,024 values, patch 32",
     [P.FB32.run]),
]
GEN_TITLE = "The generations of our runs, in time order · bold names: the newest generation in the figure"
# The text hue of a marker hue with a contrast of less than 3:1 on white has the same OKLCH hue angle. The text hue has
# a lower lightness: the highest one with a contrast of 3:1 or more. The chroma stays, or drops to the sRGB limit
# (#ccb501: 0.160 to 0.138). The contrast: #f47230 2.88 to 3.01, #e060e8 2.997 to 3.03, #ccb501 2.06 to 3.01 (contrast
# below).
TEXT_HUE = {"#f47230": "#f06e2c", "#e060e8": "#df5fe7", "#ccb501": "#a89505"}
# The table `w32768_l8_block1024_80k`: the 8 + 8-layer window-32,768 run against these 5 runs.
L8_OTHERS = [P.W8[0].run, P.BLOCK.run, P.P16.run, P.TS32.stem, P.C32.stem]


def rows():
    """[(key, name, (GM-MASE, GM-CRPS), hue, marker)]: our 9 runs, then the 2 Timestral runs."""
    out = [(r.run, NAMES[r.run], P.ours(r.run, r.decode)[STOP], r.hue, r.marker) for r in OURS]
    out += [(t.stem, NAMES[t.stem], P.timestral(t.stem)[STOP], t.hue, t.marker) for t in TIMESTRAL]
    return out


def generation(key):
    """The index in GENERATIONS of the run `key`, or None for a Timestral run."""
    return next((g for g, (_, runs) in enumerate(GENERATIONS) if key in runs), None)


def contrast(hue):
    """The contrast ratio of a hue on white (WCAG 2)."""
    rgb = [int(hue[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 1.05 / (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] + 0.05)


def text_hue(hue):
    """The text hue of the name of one of our runs: the hue of its marker, or its darker shade (TEXT_HUE)."""
    out = TEXT_HUE.get(hue, hue)
    assert contrast(out) >= 3, (hue, out)
    return out


def gen_line(g):
    """The legend line of generation g: its code names, then its facts."""
    facts, runs = GENERATIONS[g]
    return f"generation {g + 1}: {', '.join(P.CODES[r] for r in runs)} ({facts})"


def table(key, others=None):
    """The markdown of a table of details.json: the run `key` minus each other run (all the rows of the figure, or
    the keys `others` in their order)."""
    noise = (P.NOISE["mase"], P.NOISE["crps"])
    sign = lambda v: f"{v:+.4f}".replace("-", "\u2212")
    verdict = lambda d, t: "inside" if abs(d) <= t else ("beyond, lower" if d < 0 else "beyond, higher")
    data = {row[0]: row for row in rows()}
    _, name, own, _, _ = data[key]
    one_line = lambda n: n.replace("\n", " · ")
    out = ["| Run | GM-MASE / GM-CRPS | This run minus the run | Against the noise thresholds (GM-MASE / GM-CRPS) |",
           "|---|---|---|---|",
           f"| {one_line(name)} (this run) | {own[0]:.4f} / {own[1]:.4f} | n/a | n/a |"]
    for k in others or [k for k in data if k != key]:
        _, other, v, _, _ = data[k]
        d = (own[0] - v[0], own[1] - v[1])
        out.append(f"| {one_line(other)} | {v[0]:.4f} / {v[1]:.4f} | {sign(d[0])} / {sign(d[1])} | "
                   f"{verdict(d[0], noise[0])} / {verdict(d[1], noise[1])} |")
    return "\n".join(out)


def main():
    data = rows()
    order = sorted(data, key=lambda row: row[2][0])
    fig, axes = plt.subplots(1, 2, figsize=(15, 9.6), sharey=True)
    fig.suptitle("At 80k: our 3 window-32,768 runs with forecast blocks of up to 1,024 values against 8 runs. "
                 "Context 8,192, all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    best = P.ours(BEST.run, BEST.decode)[STOP]
    for m, (metric, label) in enumerate(SC.METRICS):
        ax = axes[m]
        SC.style(ax)
        noise = P.NOISE[metric]
        ax.axvspan(best[m] - noise, best[m] + noise, color=BEST.hue, alpha=0.12, linewidth=0, zorder=0, label=BAND)
        ax.axvline(best[m], color=BEST.hue, linewidth=0.9, zorder=1)
        for y, (key, _, v, hue, marker) in enumerate(order):
            ax.plot([v[m]], [y], color=hue, marker=marker, markersize=P.SIZE.get(marker, 8.5) + 2,
                    linestyle="none", zorder=3)
        ax.set_xlabel(f"{label} at 80k, lower is better", color=SC.INK2, fontsize=9.5)
        ax.set_title(label, color=SC.INK, fontsize=10.5, loc="left")
    axes[0].set_yticks(range(len(order)), [P.legend_name(row[0], row[1]) for row in order], fontsize=9.5)
    present = sorted({generation(row[0]) for row in order} - {None})
    for tick, row in zip(axes[0].get_yticklabels(), order):
        g = generation(row[0])
        tick.set_color(SC.INK if g is None else text_hue(row[3]))
        if g == present[-1]:
            tick.set_fontweight("bold")
    axes[0].set_ylim(len(order) - 0.5, -0.5)  # the lowest GM-MASE on top
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    below = P.text_under(fig, 0.12, SHARED)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Patch(visible=False) for _ in range(len(present) + 1)]  # text only: GEN_TITLE, then the generations
    labels += [GEN_TITLE] + [gen_line(g) for g in present]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, below - 0.01), frameon=False, fontsize=8.6,
               labelcolor=SC.INK)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.15)
    print("wrote", OUT)
    print(table(P.BLOCK.run))
    print()
    print(table(P.L8.run, L8_OTHERS))


if __name__ == "__main__":
    main()
