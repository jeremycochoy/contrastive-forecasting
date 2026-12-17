"""The GM-MASE and GM-CRPS gaps of our 4 EMA-ramp runs at window 8,192 to the 2 Timestral runs of window 8,192.

    python3 plot_gaps_w8192.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/gaps_w8192.png and prints each gap. A gap: the row `ts` of results/<run>/scores.csv (B4 with the
Timestral decode, context 8,192, all 97 configurations) minus the Timestral run at the same step
(results/timestral_moirai_cov8h_d2z_terms.csv or results/timestral_moirai_cov8h_d2z_conv3_terms.csv, term all).
The runs, hues, markers and names: W8 of plot_scores_p32.py. The columns: minus moirai_cov8h_d2z_conv3 and minus
moirai_cov8h_d2z. The rows: GM-MASE and GM-CRPS. The 2 panels of a row share one y range. The gray band:
one noise threshold below and above 0. Our 2 runs at window 32,768 stay in the right column of plots/scores_p32.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plot_scores_p32 as P  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

OUT = P.EXP / "plots" / "gaps_w8192.png"
COLUMNS = [(P.C8, "minus the Timestral run with convolution (moirai_cov8h_d2z_conv3, kernel 3, value space)"),
           (P.TS8, "minus the Timestral run with no convolution (moirai_cov8h_d2z, value space)")]
ROWS = ["GM-MASE: ours minus Timestral", "GM-CRPS: ours minus Timestral"]


def gaps(run, stem):
    """{stop_k: (GM-MASE gap, GM-CRPS gap)} of one of our runs minus one Timestral run at the same step."""
    own, ref = P.ours(run.run, run.decode), P.timestral(stem)
    return {k: (own[k][0] - ref[k][0], own[k][1] - ref[k][1]) for k in sorted(own)}


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.2), sharey="row")
    fig.suptitle("Our 4 EMA-ramp runs at window 8,192 minus the 2 Timestral runs of window 8,192, context 8,192, "
                 "all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    stops = set()
    for c, (ts, column) in enumerate(COLUMNS):
        for m, row in enumerate(ROWS):
            ax = axes[m, c]
            SC.style(ax)
            noise = P.NOISE[("mase", "crps")[m]]
            ax.axhspan(-noise, noise, color=P.GRAY, alpha=0.10, linewidth=0, label=P.BAND, zorder=0)
            ax.axhline(0, color=SC.INK2, linewidth=0.8, zorder=1)
            for i, r in enumerate(P.W8):
                g = gaps(r, ts.stem)
                stops |= set(g)
                ax.plot(list(g), [v[m] for v in g.values()], color=r.hue, marker=r.marker, markersize=8.5,
                        linewidth=2.2, label=r.name, zorder=3.1 - 0.05 * i)
                print(f"{column[:31]:31s} {row[:7]} {r.run}: "
                      + ", ".join(f"{k}k {v[m]:+.4f}" for k, v in g.items()))
            ax.tick_params(labelleft=True)
            if m == 0:
                ax.set_title(column, color=SC.INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{row}\nlower is better", color=SC.INK2, fontsize=9)
            if m == 1:
                ax.set_xlabel("Step of the D2Z run", color=SC.INK2, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(sorted(stops), [f"{k}k" for k in sorted(stops)], fontsize=8.5)
        ax.set_xlim(min(stops) - 4, max(stops) + 4)
    top = 0.29  # the panels end above this height (figure fraction)
    fig.tight_layout(rect=(0, top, 1, 0.97))
    fig.text(0.01, top - 0.005, P.SHARED, ha="left", va="top", color=SC.INK, fontsize=8.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handle = dict(zip(labels, handles))
    names = [r.name for r in P.W8] + [P.BAND]
    leg = fig.legend([handle[n] for n in names], names, loc="upper left", bbox_to_anchor=(0.01, top - 0.073),
                     frameon=False, fontsize=8.4, labelcolor=SC.INK, alignment="left", ncols=2)
    leg.get_title().set_color(SC.INK)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
