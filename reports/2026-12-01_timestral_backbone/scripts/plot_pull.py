"""One figure: the pull of the 2 positive pairs of the contrastive loss over the saves of a run.

    python3 plot_pull.py ../results/pull_check/pull_cw1.json ../plots/pull_cw1.png   # from scripts/
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FORECAST, LATENT = "#f47230", "#6a4ce2"     # validated with the 3 fills of the loss stackplot (validate_palette.py)
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def by_save(rows):
    """{step k: [rows of the batches]} in step order."""
    out = {}
    for r in rows:
        k = int(r["save"].rsplit("_", 1)[1].replace("k.pth", ""))
        out.setdefault(k, []).append(r)
    return dict(sorted(out.items()))


def mean_of(saves, get):
    return np.array([np.mean([get(r) for r in rs]) for rs in saves.values()])


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel("Training step", color=INK2, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK2, labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def line(ax, x, y, hue, marker, label, dashed=False):
    ax.plot(x, y, color=hue, marker=None if dashed else marker, markersize=6, linewidth=2 if not dashed else 1.3,
            linestyle="--" if dashed else "-", label=label, markeredgecolor="white", markeredgewidth=0.6)
    ax.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                color=INK, fontsize=8.5)


def encoder_norm(g):
    return (g.get("patch_embedding", 0.0) ** 2 + g.get("encoder_layers", 0.0) ** 2) ** 0.5


def main(src, dst):
    saves = by_save(json.load(open(src)))
    k = np.array(list(saves))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    fig.suptitle("Pull of the 2 positive pairs: the 1 / 0.025 / 0.25 run, tau 0.3, EMA ramp 0.99995 to 1",
                 x=0.01, y=0.985, ha="left", color=INK, fontsize=12.5)
    fig.text(0.01, 0.915, "pull of a pair: minus the derivative of the contrastive loss with respect to the cosine "
             "of the pair", ha="left", va="center", color=INK2, fontsize=9.5)

    ax = axes[0]
    for key, q, hue, marker, name in (("s_f", "s_f_q", FORECAST, "o", "forecast pair, cos(f_t, teacher h_t+1)"),
                                      ("s_r", "s_r_q", LATENT, "s", "representation pair, cos(h_t, teacher h_t)")):
        lo, hi = mean_of(saves, lambda r: r[q][0]), mean_of(saves, lambda r: r[q][2])
        ax.fill_between(k, lo, hi, color=hue, alpha=0.13, linewidth=0)
        line(ax, k, mean_of(saves, lambda r: r[key]), hue, marker, name)
    style(ax, "Cosine of each pair (mean, band: 10 % to 90 %)", "Cosine (1 = same direction)")

    ax = axes[1]
    w_f = mean_of(saves, lambda r: r["w_f"])
    line(ax, k, w_f, FORECAST, "o", "forecast pair")
    line(ax, k, 1 - w_f, LATENT, "s", "representation pair")
    for t in ("2.0", "1.0", "0.1"):
        if all(t in r["share_f_tau"] for rs in saves.values() for r in rs):
            line(ax, k, mean_of(saves, lambda r: r["share_f_tau"][t]), FORECAST, "o",
                 f"forecast pair at tau {float(t):g}", dashed=True)
    ax.set_ylim(0, 1)
    style(ax, "Share of the pull in the numerator (dashed: other tau)", "Share (forecast + representation = 1)")

    ax = axes[2]
    line(ax, k, mean_of(saves, lambda r: encoder_norm(r["grad_f"])), FORECAST, "o", "forecast pair, encoder")
    line(ax, k, mean_of(saves, lambda r: encoder_norm(r["grad_r"])), LATENT, "s", "representation pair, encoder")
    line(ax, k, mean_of(saves, lambda r: r["grad_f"].get("forecaster", 0.0)), FORECAST, "o",
         "forecast pair, forecaster", dashed=True)
    ax.set_yscale("log")
    style(ax, "Gradient norm on the weights", "Gradient norm (log scale)")

    for ax in axes:
        ax.set_xlim(k[0] - 1, k[-1] * 1.42)
        ax.set_xticks(k[k % 10 == 0] if len(k) > 6 else k)
        ax.set_xticklabels([f"{v}k" for v in (k[k % 10 == 0] if len(k) > 6 else k)])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(dst, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
