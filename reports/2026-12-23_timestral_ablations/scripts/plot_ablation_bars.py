"""cf#513: the ablation rows against their reference at one stop, as horizontal bars (the change of GM-MASE and
GM-CRPS, all horizons, at the contexts 32,768, 8,192 and 1,024). Run it again to update:
    python3 plot_ablation_bars.py [--stop 10]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_scores_by_horizon import CONTEXTS, ours_points

OUT = Path(__file__).parent
REF_L = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"   # [E+Lrep]
REF_C = "timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"    # blue with the sphere
L_ROWS = [("0", "second seed", "_ab00_seed2"), ("1", "no forked ARMA series", "_ab01_noarma"),
          ("2", "no crossfade series", "_ab02_nocrossfade"), ("3", "no mixup", "_ab03_nomixup"),
          ("4", "EWMA normalisation", "_ab04_ewma"), ("8", "no depthwise conv", "_ab08_noconv"),
          ("9", "DropKey 0.1", "_ab09_dropkey01"), ("11", "no EMA teacher", "_ab11_noema"),
          ("12", "no SIGReg on e", "_ab12_nosigrege"), ("13", "no SIGReg on h", "_ab13_nosigregh"),
          ("16", "no EMA teacher, no L_rep", "_ab16_noema_norep"), ("17", "no SIGReg on e and h", "_ab17_nosigreg"),
          ("18", "constant EMA momentum", "_ab18_emaconst")]
C_ROWS = [("C1", "no representation positive", None), ("C4", "no sphere", "_abC4_nosphere"),
          ("C5", "no EMA teacher", "_abC5_noema"), ("C6", "no SIGReg on e and h", "_abC6_nosigreg"),
          ("C7", "constant EMA momentum", "_abC7_emaconst")]
C1_RUN = "timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
NOISE = {"mase": 0.0186, "crps": 0.0105}
HUES = {32768: "#0072b2", 8192: "#e69f00", 1024: "#009e73"}


def value(run, decode, metric, stop):
    return dict(ours_points(run, decode, "all", metric)).get(stop)


def deltas(ref, rows, stop):
    """[(label, {(context, metric): change or None})] of the rows that have at least one score at the stop."""
    out = []
    for num, name, suffix in rows:
        run = C1_RUN if suffix is None else ref + suffix
        d = {}
        for ctx, dec in CONTEXTS:
            for m in ("mase", "crps"):
                v, r = value(run, dec, m, stop), value(ref, dec, m, stop)
                d[(ctx, m)] = None if v is None or r is None else v - r
        if any(x is not None for x in d.values()):
            out.append((f"{num} · {name}", d))
    return out


def draw(rows, ref_name, stop, name):
    fig, axes = plt.subplots(1, 2, figsize=(15, 1.0 + 0.62 * len(rows)), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, m in zip(axes, ("mase", "crps")):
        ax.axvspan(-NOISE[m], NOISE[m], color="#ececec", zorder=0)
        ax.axvline(0, color="#9a9a9a", lw=1, zorder=1)
        for i, (ctx, _) in enumerate(CONTEXTS):
            vals = [d[(ctx, m)] for _, d in rows]
            ax.barh(y + (1 - i) * 0.26, [0 if v is None else v for v in vals], height=0.24, color=HUES[ctx],
                    label=f"context {ctx:,}", zorder=2)
        ax.set_title(f"change of GM-{m.upper()} against {ref_name} (lower is better)\n"
                     f"grey band: the noise threshold ±{NOISE[m]}", fontsize=11)
        ax.grid(axis="x", color="#e7e7e7", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, [label for label, _ in rows])
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(f"cf#513 · ablation at {stop}k steps · each row: the reference with one change · all horizons · "
                 "D2Z 15k head, Timestral decode", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / name
    fig.savefig(out, dpi=90)
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stop", type=int, default=10)
    stop = p.parse_args().stop
    for ref, rows, ref_name, name in ((REF_L, L_ROWS, "[E+Lrep]", f"ablation_lalign_{stop}k.png"),
                                      (REF_C, C_ROWS, "the contrastive reference", f"ablation_contrastive_{stop}k.png")):
        found = deltas(ref, rows, stop)
        if found:
            draw(found, ref_name, stop, name)
        print(f"{ref_name}: {len(found)} rows with a score at {stop}k")


if __name__ == "__main__":
    main()
