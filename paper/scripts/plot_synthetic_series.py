"""Examples of the synthetic series of the Data section.

(a) A forked ARMA pair: one shared ARIMA(p, 1, q) past, then two futures.
(b) A crossfade C of two series A and B, each at zero mean and unit
    variance. In training A and B are real windows of the batch. Here they
    are two ARIMA series, so that the figure needs no data file.

The draws follow the text of the Data section: orders uniform in 1..8,
standard normal coefficients rescaled to an l1 norm of at most 0.95, a
burn-in of 200 steps, a fork uniform in [T/4, 3T/4], per-branch coefficients
plus N(0, 0.05) noise clipped to the same bound, then a cumulative sum.

Writes paper/figures/synthetic_forked_arma.pdf and
paper/figures/synthetic_crossfade.pdf.
Usage: python3 paper/scripts/plot_synthetic_series.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parent.parent
OUT_DIR = PAPER / "figures"
T = 1024
BOUND = 0.95
BURN_IN = 200
BLUE, VERMILLION, INK, MUTED = "#0072B2", "#D55E00", "#222222", "#888888"
PURPLE = "#CC79A7"


def clip_l1(c):
    norm = np.abs(c).sum()
    return c * (BOUND / norm) if norm > BOUND else c


def arma_step(phi, theta, x_hist, e_hist, e):
    ar = sum(phi[i] * x_hist[-1 - i] for i in range(len(phi)))
    ma = sum(theta[j] * e_hist[-1 - j] for j in range(len(theta)))
    return ar + ma + e


def forked_arma(rng):
    p, q = rng.integers(1, 9, size=2)
    phi, theta = clip_l1(rng.standard_normal(p)), clip_l1(rng.standard_normal(q))
    fork = int(rng.integers(T // 4, 3 * T // 4 + 1))
    lag = max(p, q)
    x, e = [0.0] * lag, [0.0] * lag
    for _ in range(BURN_IN + fork):
        eps = rng.standard_normal()
        x.append(arma_step(phi, theta, x, e, eps))
        e.append(eps)
    branches = []
    for _ in range(2):
        ph = clip_l1(phi + 0.05 * rng.standard_normal(p))
        th = clip_l1(theta + 0.05 * rng.standard_normal(q))
        xb, eb = list(x), list(e)
        for _ in range(T - fork):
            eps = rng.standard_normal()
            xb.append(arma_step(ph, th, xb, eb, eps))
            eb.append(eps)
        branches.append(np.cumsum(xb[lag + BURN_IN:]))
    return branches, fork


def zscore(x):
    return (x - x.mean()) / x.std()


def crossfade(rng, a, b):
    mid = rng.uniform(0, T)
    width = T * np.exp(rng.uniform(np.log(1 / 128), 0))
    s = np.clip((np.arange(T) - (mid - width / 2)) / width, 0.0, 1.0)
    return (1 - s) * a + s * b


def plot_crossfade(a, b):
    """C copies A up to k, blends A into B from k to 2k, then copies B.

    k = T/3: one draw of the training distribution (midpoint T/2, width
    T/3), picked so that the three parts are easy to see.
    """
    k = T // 3
    t = np.arange(T)
    s = np.clip((t - k) / k, 0.0, 1.0)
    c = (1 - s) * a + s * b
    fig, (ax, axs) = plt.subplots(
        2, 1, figsize=(3.9, 2.3), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    for x in (ax, axs):
        x.axvspan(k, 2 * k, color="#eeeeee", lw=0)
        x.tick_params(labelsize=6, colors=MUTED)
        x.set_xlim(0, T)
    # A and B thin and faint. C is thick and takes the colour of the
    # series it copies: blue where C = A, vermillion where C = B, and a
    # mix of the two (purple) in the transition.
    ax.plot(t, a, color=BLUE, lw=0.6, alpha=0.6, label="A")
    ax.plot(t, b, color=VERMILLION, lw=0.6, alpha=0.6, label="B")
    for lo, hi, col, lab in ((0, k, BLUE, "crossfade C"), (k, 2 * k, PURPLE, None),
                             (2 * k, T, VERMILLION, None)):
        ax.plot(t[lo:hi + 1], c[lo:hi + 1], color=col, lw=1.4, label=lab)
    top = ax.get_ylim()[1]
    for x0, txt, col in ((k / 2, "C = A", BLUE), (1.5 * k, "transition", PURPLE),
                         (2.5 * k, "C = B", VERMILLION)):
        ax.text(x0, top, txt, ha="center", va="top", fontsize=7, color=col)
    axs.plot(t, s, color=INK, lw=1.0)
    axs.set_ylim(-0.1, 1.1)
    axs.set_yticks([0, 1])
    axs.set_ylabel("$s_t$", fontsize=7)
    axs.set_xlabel("step", fontsize=7)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.17)
    fig.savefig(OUT_DIR / "synthetic_crossfade.pdf")
    plt.close(fig)
    print(f"wrote {OUT_DIR / 'synthetic_crossfade.pdf'}")


def main():
    rng = np.random.default_rng(7)
    (s1, s2), fork = forked_arma(rng)
    # A is the first future of panel (a). B is one more draw of the same
    # generator. Both at zero mean and unit variance, as in training.
    a = zscore(s1)
    b = zscore(forked_arma(np.random.default_rng(11))[0][0])
    t = np.arange(T)

    plt.rcParams.update({"font.size": 8, "legend.handlelength": 1.6,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save(draw, name):
        fig, ax = plt.subplots(figsize=(3.9, 1.7))
        draw(ax)
        ax.set_xlim(0, T)
        ax.set_xlabel("step", fontsize=7)
        ax.tick_params(labelsize=6, colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        fig.tight_layout()
        fig.savefig(OUT_DIR / name)
        plt.close(fig)
        print(f"wrote {OUT_DIR / name}")

    def forked(ax):
        ax.plot(t[fork:], s2[fork:], color=VERMILLION, lw=1.0, label="future 2")
        ax.plot(t[fork:], s1[fork:], color=BLUE, lw=1.0, label="future 1")
        ax.plot(t[:fork + 1], s1[:fork + 1], color=INK, lw=1.0, label="shared past")
        ax.axvline(fork, color=MUTED, lw=0.6, ls=":")
        ax.legend(frameon=False, fontsize=7, loc="lower left")

    save(forked, "synthetic_forked_arma.pdf")
    plot_crossfade(a, b)

if __name__ == "__main__":
    main()
