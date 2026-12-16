"""One figure: the pull of each positive pair as a function of tau, on one save (tau_sweep.py).

    python3 plot_tau.py ../results/pull_check/tau_sweep_50k.json ../plots/tau_sweep_50k.png   # from scripts/
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_pull import FORECAST, LATENT, INK, INK2, GRID, encoder_norm  # noqa: E402

RUN_TAU = 0.3


def by_tau(rows, get):
    taus = sorted({r["tau"] for r in rows})
    return np.array(taus), np.array([np.mean([get(r) for r in rows if r["tau"] == t]) for t in taus])


def style(ax, title, ylabel):
    ax.set_xscale("log")
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel("tau (log scale)", color=INK2, fontsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK2, labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axvline(RUN_TAU, color=INK2, linewidth=0.9, linestyle=":")
    ax.text(RUN_TAU * 1.05, 0.98, "the run: tau 0.3", transform=ax.get_xaxis_transform(), color=INK2,
            fontsize=8.5, va="top")


def line(ax, x, y, hue, marker, label, above):
    """A line with its name at its left end (the lines meet at a large tau), above or below the line."""
    ax.plot(x, y, color=hue, marker=marker, markersize=6, linewidth=2, label=label,
            markeredgecolor="white", markeredgewidth=0.6)
    ax.annotate(label, (x[0], y[0]), xytext=(4, 9 if above else -14), textcoords="offset points", va="center",
                color=INK, fontsize=8.5)


def crossing(x, a, b):
    """The tau where a passes b (log interpolation), or None."""
    d = a - b
    for i in range(len(d) - 1):
        if d[i] < 0 <= d[i + 1]:
            lx = np.log(x[i]) + (np.log(x[i + 1]) - np.log(x[i])) * (-d[i]) / (d[i + 1] - d[i])
            return float(np.exp(lx))
    return None


def main(src, dst):
    rows = json.load(open(src))
    save = rows[0]["save"].rsplit("_", 1)[1].replace(".pth", "")
    taus, share = by_tau(rows, lambda r: r["share_f"])
    _, g_f = by_tau(rows, lambda r: encoder_norm(r["grad_f"]))
    _, g_r = by_tau(rows, lambda r: encoder_norm(r["grad_r"]))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    fig.suptitle(f"Pull of each positive pair as a function of tau, at the {save} save of the run 1 / 0.025 / 0.25 "
                 "(its cosines held, EMA ramp 0.99995 to 1)", x=0.01, ha="left", color=INK, fontsize=12)
    ax = axes[0]
    line(ax, taus, share, FORECAST, "o", "forecast pair", above=False)
    line(ax, taus, 1 - share, LATENT, "s", "representation pair", above=True)
    ax.set_ylim(0, 1)
    style(ax, "Share of the pull in the numerator", "Share (forecast + representation = 1)")
    ax = axes[1]
    line(ax, taus, g_f, FORECAST, "o", "forecast pair", above=False)
    line(ax, taus, g_r, LATENT, "s", "representation pair", above=True)
    ax.set_yscale("log")
    cross = crossing(taus, g_f, g_r)
    if cross:
        ax.axvline(cross, color=INK, linewidth=0.9)
        ax.text(cross * 1.07, 0.55, f"forecast passes\nrepresentation: tau {cross:.2f}", transform=ax.get_xaxis_transform(),
                color=INK, fontsize=8.5)
    style(ax, "Gradient norm on the encoder (patch embedding + encoder layers)", "Gradient norm (log scale)")
    for ax in axes:
        ax.set_xlim(taus[0] / 1.2, taus[-1] * 1.3)
        ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(dst, dpi=150)
    print(f"crossing on the encoder: {cross}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
