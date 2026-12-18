"""The GM-MASE and GM-CRPS gaps of our 11 EMA-ramp runs to the same-window Timestral runs.

    python3 plot_gaps.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes 2 figures and prints each gap:
- plots/gaps_conv3.png: minus the Timestral run with convolution (moirai_cov8h_d2z_conv3 at window 8,192,
  moirai_cov8h_d2z_32k_conv3 at window 32,768).
- plots/gaps_noconv.png: minus the Timestral run with no convolution (moirai_cov8h_d2z, moirai_cov8h_d2z_32k).
A gap: our score (results/<run>/scores.csv, B4 with the Timestral decode, context 8,192, all 97 configurations: the
row `ts` of the 4 runs at window 8,192, the row `ts_c8192` of the 7 runs at window 32,768) minus the Timestral run
at the same step (results/timestral_moirai_cov8h_d2z*_terms.csv, term all). The runs, hues, markers and names: W8 and
W32 of plot_scores_p32.py, with the code name and the tag of legend_name. The columns: window 8,192 and window
32,768. The rows: GM-MASE and GM-CRPS. Each panel has its own y range, with 0, the band and the points. The gray
band: one noise threshold below and above 0. At each stop, the 2 stars have the x positions of SHIFT of
plot_scores_p32.py (the 5-point star 1.5k to the left of the stop, the 4-point star 1.5k to the right), thus you can
see both stars. The X of the patch-32 run with forecast blocks of up to 1,024 values stays at its stop.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plot_scores_p32 as P  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

FIGURES = [  # (file, figure title, the parameters of its 2 Timestral runs, the 2 columns: (Timestral run, title))
    ("gaps_conv3.png",
     "Our 11 EMA-ramp runs minus the same-window Timestral run with convolution, context 8,192, "
     "all 97 configurations", f"{P.TS_PARAMS['conv3']} parameters",
     [(P.C8, "runs trained on windows of 8,192 values: minus the Timestral run with convolution\n(moirai_cov8h_d2z_conv3, kernel 3, value space)"),
      (P.C32, "runs trained on windows of 32,768 values: minus the Timestral run with convolution\n"
              "(moirai_cov8h_d2z_32k_conv3, kernel 3, value space)")]),
    ("gaps_noconv.png",
     "Our 11 EMA-ramp runs minus the same-window Timestral run with no convolution, context 8,192, "
     "all 97 configurations", f"{P.TS_PARAMS['none']} parameters",
     [(P.TS8, "runs trained on windows of 8,192 values: minus the Timestral run with no convolution\n(moirai_cov8h_d2z, value space)"),
      (P.TS32, "runs trained on windows of 32,768 values: minus the Timestral run with no convolution\n"
              "(moirai_cov8h_d2z_32k, value space)")]),
]
ROWS = ["GM-MASE: ours minus Timestral", "GM-CRPS: ours minus Timestral"]


def gaps(run, stem):
    """{stop_k: (GM-MASE gap, GM-CRPS gap)} of one of our runs minus one Timestral run at the same step."""
    own, ref = P.ours(run.run, run.decode), P.timestral(stem)
    return {k: (own[k][0] - ref[k][0], own[k][1] - ref[k][1]) for k in sorted(own)}


def figure(out, title, ts_params, columns):
    fig, axes = plt.subplots(2, 2, figsize=(P.FIG_WIDTH, 9.2))
    fig.suptitle(title, x=0.01, ha="left", color=SC.INK, fontsize=12)
    stops = set()
    for c, ((ts, column), (_, runs, _, _)) in enumerate(zip(columns, P.COLUMNS)):
        for m, row in enumerate(ROWS):
            ax = axes[m, c]
            SC.style(ax)
            noise = P.NOISE[("mase", "crps")[m]]
            ax.axhspan(-noise, noise, color=P.GRAY, alpha=0.10, linewidth=0, label=P.BAND, zorder=0)
            ax.axhline(0, color=SC.INK2, linewidth=0.8, zorder=1)
            shown = [-noise, noise]  # the band and the points set the y range of the panel
            for i, r in enumerate(runs):
                g = gaps(r, ts.stem)
                stops |= set(g)
                shown += [v[m] for v in g.values()]
                ax.plot(P.xs(r.run, list(g)), [v[m] for v in g.values()], color=r.hue, marker=r.marker,
                        markersize=P.SIZE.get(r.marker, 8.5),
                        linewidth=2.2, linestyle=P.joined(g), label=P.legend_name(r.run, r.name), zorder=P.ORDER(r, i))
                print(f"{out[:-4]:11s} {row[:7]} {r.run}: " + ", ".join(f"{k}k {v[m]:+.4f}" for k, v in g.items()))
            pad = (max(shown) - min(shown)) * 0.06
            ax.set_ylim(min(shown) - pad, max(shown) + pad)
            if m == 0:
                ax.set_title(column, color=SC.INK, fontsize=10.5, loc="left")
            ax.set_ylabel(f"{row}\nlower is better", color=SC.INK2, fontsize=9)
            if m == 1:
                ax.set_xlabel("Step of the D2Z run", color=SC.INK2, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(sorted(stops), [f"{k}k" for k in sorted(stops)], fontsize=8.5)
        ax.set_xlim(min(stops) - 4, max(stops) + 4)
    top = 0.37  # the panels end above this height (figure fraction)
    fig.tight_layout(rect=(0, top, 1, 0.97))
    below = P.text_under(fig, top, P.shared(ts_params))
    for c, (_, runs, _, legend_title) in enumerate(P.COLUMNS):  # one legend for each column, the band at the right
        handles, labels = axes[0, c].get_legend_handles_labels()
        handle = dict(zip(labels, handles))
        names = [P.legend_name(r.run, r.name) for r in runs] + ([P.BAND] if c == 1 else [])
        leg = fig.legend([handle[n] for n in names], names, loc="upper left", bbox_to_anchor=(0.01 + 0.5 * c, below - 0.008),
                         title=legend_title, frameon=False, fontsize=8.4, labelcolor=SC.INK, title_fontsize=8.6,
                         alignment="left")
        leg.get_title().set_color(SC.INK)
    fig.savefig(P.EXP / "plots" / out, dpi=150, bbox_inches="tight", pad_inches=0.15)
    print("wrote", out)


def main():
    for out, title, ts_params, columns in FIGURES:
        figure(out, title, ts_params, columns)


if __name__ == "__main__":
    main()
