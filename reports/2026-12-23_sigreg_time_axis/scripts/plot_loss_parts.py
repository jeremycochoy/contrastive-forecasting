"""cf#528 figure 4: the weighted parts of the training loss of RSphere at λ=1/100, λ=1/41, λ=1/10 and λ=1/2, of RSphere
λ=1/41 at c=1.44, of Clean at λ=1/41 and λ=1/2, of RSphere λ=1/100, λ=1/41 and λ=1/10 from 80k, and of RSphere λ=1/41
and λ=1/100 with the target detached, stacked, one panel each.
RSphere λ=1/41 from 80k is a new run from the 80k save of RSphere λ=1/41, with a new D2Z of 80k steps and --seed 2: its
panel shows the steps of the new run (step k is step 80,000 + k of the training). RSphere λ=1/100 and λ=1/10 from 80k
are the same new run from the 80k saves of RSphere λ=1/100 and λ=1/10. The top row has RSphere at λ=1/100, 1/41, 1/10
and 1/2. The panel of each run from 80k is under the panel of the run of its 80k save, and the panel of Clean λ=1/2 is
under that of RSphere λ=1/2. The bottom row has RSphere λ=1/41 at c=1.44, Clean λ=1/41, and the 2 runs with the
target detached (--align-stop-gradient true): the trainer of λ=1/41 stopped at step 44,860 after its 40k save, and that
of λ=1/100 at step 26,600 after its 20k save, then resumed from its 25k save to 80k (its _r2 file).

    python3 plot_loss_parts.py   # from reports/2026-12-23_sigreg_time_axis/scripts/

Data: results/<run>/<run>_losses.csv.gz. RSphere also has the _r4 resume file: the base file keeps only the steps
before the first step of the resume. A part is a logged term times its coefficient in the λ form of the loss:
λ × (each SIGReg term) + (1 − λ) × L_align. RSphere λ=1/100 logs this loss (--lambda 0.01). The other runs log the loss
with --align-weight: 40, 9 or 1 × L_align (4 × --align-weight 10, 2.25 or 0.25) + 1 × each SIGReg term, that is
the λ form divided by λ. The script stops when the parts do not add up to the logged loss times λ (times 1 for
λ=1/100). The steps go into 80 bins: 90 points of equal spacing on a log scale, rounded to whole steps with the duplicates
removed, give their edges. Writes plots/loss_parts.png.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STEM = "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_"
SG_SUFFIX = "sgtarget_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
SGL100_SUFFIX = "sgtarget_lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k"
# (title, the run name after STEM, λ, the factor from the logged loss to the λ form)
PANELS = [("RSphere λ=1/100", "lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k", 1 / 100, 1),
          ("RSphere λ=1/41", "sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k", 1 / 41, 1 / 41),
          ("RSphere λ=1/10", "lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k", 1 / 10, 1 / 10),
          ("RSphere λ=1/2", "lalign1_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k", 1 / 2, 1 / 2),
          ("RSphere λ=1/100, new D2Z from 80k",
           "lambda0p01_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k_from80k_seed2_d2z80k", 1 / 100, 1),
          ("RSphere λ=1/41, new D2Z from 80k",
           "sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k_from80k_seed2_d2z80k", 1 / 41, 1 / 41),
          ("RSphere λ=1/10, new D2Z from 80k",
           "lalign9_sigregh0_sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k_from80k_seed2_d2z80k", 1 / 10, 1 / 10),
          ("Clean λ=1/2", "lalign1_sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k", 1 / 2,
           1 / 2),
          ("RSphere λ=1/41, c=1.44", "sigregh0_sigregt1_sigregbatch1_sigregressphere1c144_b64_fb64_d2z80k", 1 / 41, 1 / 41),
          ("Clean λ=1/41", "sigregh0_sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k", 1 / 41, 1 / 41),
          ("RSphere λ=1/41, detached target", SG_SUFFIX, 1 / 41, 1 / 41),
          ("RSphere λ=1/100, detached target", SGL100_SUFFIX, 1 / 100, 1)]
# L_align and SIGReg on e keep their hues of the stack plot of the backbone report. The validator of the dataviz
# skill: worst OKLab Delta E 12.7 (CVD) on the adjacent bands, 18.2 (normal vision) on all pairs.
PARTS = [("l_align", "L_align", "#e34a7b"), ("sigreg_e", "SIGReg on e", "#00a0c8"),
         ("sigreg_t", "SIGReg on h along T", "#f2a600"), ("sigreg_batch", "SIGReg on h along B", "#008a17"),
         ("sigreg_residual", "SIGReg on the forecast residual", "#7ce0a3"),
         ("sigreg_f_t", "SIGReg on f along T", "#6a4ce2"), ("sigreg_f_batch", "SIGReg on f along B", "#9c6b30")]
BINS = 90
LAST = 80_000
LAST_STEP = {STEM + SG_SUFFIX: 44_860}


def order(path):
    m = re.search(r"_r(\d+)_losses", path.name)
    return int(m.group(1)) if m else 1


def read_run(name):
    """One frame from the base file and its _rK resume files, joined by step."""
    frames = [pd.read_csv(f) for f in sorted((RESULTS / name).glob(f"{name}*_losses.csv.gz"), key=order)]
    for i in range(len(frames) - 1):
        frames[i] = frames[i][frames[i].step < frames[i + 1].step.iloc[0]]
    d = pd.concat(frames, ignore_index=True)
    assert d.step.iloc[0] == 1 and (d.step.diff().dropna() == 1).all() and d.step.iloc[-1] == LAST_STEP.get(name, LAST)
    return d


def parts(name, lam, to_lambda_form):
    d = read_run(name)
    keys = [k for k, _, _ in PARTS if k in d.columns]
    p = lam * d[["step"] + keys]
    p["step"], p["l_align"] = d.step, (1 - lam) * d.l_align
    loss = to_lambda_form * d.loss
    gap = ((p[keys].sum(axis=1) - loss).abs() / loss.abs()).max()
    print(f"{name}: {len(p)} steps, largest |sum of the parts - loss| / loss {gap:.1e}")
    assert gap < 1e-4
    edges = np.unique(np.round(np.geomspace(1, LAST + 1, BINS)).astype(int))
    bins = p.groupby(np.searchsorted(edges, p.step, side="right") - 1)
    out = bins[keys].mean()
    out["mid"] = np.sqrt(bins.step.min() * bins.step.max())
    return out, keys


def panel(ax, binned, keys, title):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    names = {k: f"λ × {n}" for k, n, _ in PARTS} | {"l_align": "(1 − λ) × L_align"}
    hues = {k: h for k, _, h in PARTS}
    ax.stackplot(binned.mid, *[binned[k] for k in keys], labels=[names[k] for k in keys],
                 colors=[hues[k] for k in keys], edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(1, LAST)
    ax.set_xticks([1, 10, 100, 1_000, 10_000, LAST], ["1", "10", "100", "1k", "10k", "80k"])
    ax.set_ylim(0, None)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK)


def main():
    fig, axes = plt.subplots(3, 4, figsize=(24.0, 12.6))
    for ax, (title, suffix, lam, to_lambda_form) in zip(axes.flat, PANELS):
        binned, keys = parts(STEM + suffix, lam, to_lambda_form)
        panel(ax, binned, keys, title)
    for ax in axes[:, 0]:
        ax.set_ylabel("Weighted part of the loss (λ form)", color=INK2, fontsize=9)
    for ax, (title, *_) in zip(axes.flat, PANELS):
        ax.set_xlabel("Step after 80k (log scale)" if "from 80k" in title else "Training step (log scale)", color=INK2,
                      fontsize=9)
    fig.tight_layout()
    out = HERE.parent / "plots" / "loss_parts.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
