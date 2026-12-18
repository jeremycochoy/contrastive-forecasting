"""The scores at 80k of the window-32,768 run with forecast blocks of up to 1,024 values against 8 runs.

    python3 plot_block1024_80k.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/block1024_80k.png and prints the table `w32768_block1024_80k` of details.json.

The run: timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k, the FLAGS of the window-32,768
run at patch 16 with --width 256 and --forecast-block 64 (results/<run>/start_record.txt). The 8 other runs:
- the 3 earlier window-32,768 runs with no L_rep: patch 16 and width 192, patch 32 and width 256, patch 32 and
  width 192
- the 3 window-8,192 runs at patch 16: the 8 + 8-layer run and the 2 runs with 6 + 6 layers
- the 2 Timestral runs at window 32,768: moirai_cov8h_d2z_32k and moirai_cov8h_d2z_32k_conv3
Each score: step 80,000, the context of 8,192 values, all 97 configurations. Our runs: B4 with the Timestral decode,
the row `ts_c8192` at window 32,768 and the row `ts` at window 8,192 of results/<run>/scores.csv. The Timestral runs:
their own scores, the term all of results/timestral_moirai_cov8h_d2z_32k*_terms.csv. The rows of the figure: in the
order of GM-MASE, the lowest on top, the same order in both panels. The band: the run ± one noise threshold
(0.0186 GM-MASE, 0.0105 GM-CRPS). The hues and the markers: those of plots/scores_p32.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plot_scores_p32 as P  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

OUT = P.EXP / "plots" / "block1024_80k.png"
STOP = 80
NAMES = {  # the facts that differ between the rows. The text under the panels gives the shared facts.
    P.BLOCK.run: "Ours · window 32,768 · patch 16 · width 256 · forecast blocks of up to 1,024 values",
    P.P16.run: "Ours · window 32,768 · patch 16 · width 192",
    P.W256.run: "Ours · window 32,768 · patch 32 · width 256",
    P.W32[0].run: "Ours · window 32,768 · patch 32 · width 192",
    P.W8[0].run: "Ours · window 8,192 · 8 + 8 layers · L_rep 1, positive pair removed",
    P.W8[1].run: "Ours · window 8,192 · 6 + 6 layers · L_rep 1, positive pair removed",
    P.W8[2].run: "Ours · window 8,192 · 6 + 6 layers · no L_rep",
    P.TS32.stem: "Timestral moirai_cov8h_d2z_32k · window 32,768 · no convolution",
    P.C32.stem: "Timestral moirai_cov8h_d2z_32k_conv3 · window 32,768 · convolution of kernel 3",
}
OURS = [P.BLOCK, P.P16, P.W256, P.W32[0], P.W8[0], P.W8[1], P.W8[2]]
TIMESTRAL = [P.TS32, P.C32]
SHARED = ("Our runs at window 32,768: no L_rep · 6 + 6 layers · batch 64 · our runs at window 8,192: patch 16 · "
          "width 192 · batch 256\n"
          "All our runs: L_align · the EMA ramp 0.99995 to 1 · from scratch · D2Z over 80,000 steps · a D2Z 15k head · "
          "B4 score with the Timestral decode\n"
          "Forecast blocks in training: our runs, up to 1/8 of the window (1,024 values at window 8,192, 4,096 values "
          "at window 32,768) if the name gives no other limit · the Timestral runs, up to 1,024 values")
BAND = ("band: our window-32,768 run with forecast blocks of up to 1,024 values ± noise threshold (the largest score "
        "gap between 2 seeds of our width-320 backbone at the stops 50k to 166k)")


def rows():
    """[(key, name, (GM-MASE, GM-CRPS), hue, marker)]: the run first, then the 8 other runs."""
    out = [(r.run, NAMES[r.run], P.ours(r.run, r.decode)[STOP], r.hue, r.marker) for r in OURS]
    out += [(t.stem, NAMES[t.stem], P.timestral(t.stem)[STOP], t.hue, t.marker) for t in TIMESTRAL]
    return out


def table():
    """The markdown of the table `w32768_block1024_80k` of details.json: the run minus each other run."""
    noise = (P.NOISE["mase"], P.NOISE["crps"])
    sign = lambda v: f"{v:+.4f}".replace("-", "\u2212")
    verdict = lambda d, t: "inside" if abs(d) <= t else ("beyond, lower" if d < 0 else "beyond, higher")
    (_, name, own, _, _), *others = rows()
    out = ["| Run | GM-MASE / GM-CRPS | This run minus the run | Against the noise thresholds (GM-MASE / GM-CRPS) |",
           "|---|---|---|---|",
           f"| {name} (this run) | {own[0]:.4f} / {own[1]:.4f} | n/a | n/a |"]
    for _, name, v, _, _ in others:
        d = (own[0] - v[0], own[1] - v[1])
        out.append(f"| {name} | {v[0]:.4f} / {v[1]:.4f} | {sign(d[0])} / {sign(d[1])} | "
                   f"{verdict(d[0], noise[0])} / {verdict(d[1], noise[1])} |")
    return "\n".join(out)


def main():
    data = rows()
    order = sorted(data, key=lambda row: row[2][0])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), sharey=True)
    fig.suptitle("At 80k: our window-32,768 run with forecast blocks of up to 1,024 values and width 256 against "
                 "8 runs. Context 8,192, all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    own = data[0][2]
    for m, (metric, label) in enumerate(SC.METRICS):
        ax = axes[m]
        SC.style(ax)
        noise = P.NOISE[metric]
        ax.axvspan(own[m] - noise, own[m] + noise, color=P.BLOCK_HUE, alpha=0.12, linewidth=0, zorder=0, label=BAND)
        ax.axvline(own[m], color=P.BLOCK_HUE, linewidth=0.9, zorder=1)
        for y, (key, _, v, hue, marker) in enumerate(order):
            ax.plot([v[m]], [y], color=hue, marker=marker, markersize=15 if marker == "*" else 10,
                    linestyle="none", zorder=3)
        ax.set_xlabel(f"{label} at 80k, lower is better", color=SC.INK2, fontsize=9.5)
        ax.set_title(label, color=SC.INK, fontsize=10.5, loc="left")
    axes[0].set_yticks(range(len(order)), [row[1] for row in order], fontsize=9.5)
    for tick, row in zip(axes[0].get_yticklabels(), order):
        if row[0] == P.BLOCK.run:
            tick.set_fontweight("bold")
    axes[0].set_ylim(len(order) - 0.5, -0.5)  # the lowest GM-MASE on top
    fig.tight_layout(rect=(0, 0.2, 1, 0.94))
    below = P.text_under(fig, 0.2, SHARED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, below - 0.01), frameon=False, fontsize=8.6,
               labelcolor=SC.INK)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.15)
    print("wrote", OUT)
    print(table())


if __name__ == "__main__":
    main()
