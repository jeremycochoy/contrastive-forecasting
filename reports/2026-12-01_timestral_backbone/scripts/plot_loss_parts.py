"""The weighted parts of the training loss of the 2 runs with blocks of 1 to 8 patches, stacked, one panel each.

    python3 plot_loss_parts.py   # from reports/2026-12-01_timestral_backbone/scripts/

Reads the losses CSVs of results/run3 (L_align) and results/run4 (joint loss tau 0.3) and writes
plots/loss_parts.png. A resume writes a new _rK file. The script joins the files by step: each
earlier file keeps only the steps before the first step of the next file, so the kept steps are
those of the save that each resume starts from.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # reports/2026-12-01_timestral_backbone
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# No hue of plot_scores_terms.py or of data_check_plot.py returns here. The validator of the
# dataviz skill, on the pairs inside each panel: worst OKLab Delta E 9.9 (CVD) and 16.5 (normal vision).
ALIGN = [("align", "40 × L_align", "#e34a7b"), ("sigreg_e", "SIGReg on e", "#00a0c8"),
         ("rep", "0.1 × L_rep", "#93a01f"), ("sigreg_h", "SIGReg on h", "#7ce0a3")]
JOINT = [("joint", "4 × joint loss, tau 0.3", "#f9d60c"), ("sigreg_e", "SIGReg on e", "#00a0c8"),
         ("sigreg_h", "SIGReg on h", "#7ce0a3")]


def read_run(run_dir, stem):
    """One frame from the base file and its _rK resume files, joined by step."""
    def order(path):
        m = re.search(r"_r(\d+)_losses", path.name)
        return int(m.group(1)) if m else 1
    files = sorted(run_dir.glob(f"{stem}*_losses.csv.gz"), key=order)
    frames = [pd.read_csv(f) for f in files]
    for i in range(len(frames) - 1):
        frames[i] = frames[i][frames[i].step < frames[i + 1].step.iloc[0]]
    d = pd.concat(frames, ignore_index=True).dropna()
    assert (d.step.diff().dropna() == 1).all(), "the joined steps are not consecutive"
    return d


def parts(run_dir, stem, kind):
    d = read_run(run_dir, stem)
    if kind == "align":
        p = pd.DataFrame({"step": d.step, "align": 40 * d.l_align, "sigreg_e": d.sigreg_e,
                          "rep": d.rep_w * d.l_rep, "sigreg_h": d.sigreg_h, "loss": d.loss})
        keys = ALIGN
    else:
        p = pd.DataFrame({"step": d.step, "joint": 4 * d.l_joint, "sigreg_e": d.sigreg_e,
                          "sigreg_h": d.sigreg_h, "loss": d.loss})
        keys = JOINT
    rel = ((p[[k for k, _, _ in keys]].sum(axis=1) - p.loss).abs() / p.loss.abs()).max()
    last = int(p.step.max())
    print(f"{run_dir.name}/{stem}: {len(p)} rows to step {last}, largest |sum - loss| / loss {rel:.1e}")
    assert rel < 1e-4
    edges = np.unique(np.round(np.geomspace(1, last + 1, 90)).astype(int))
    p["bin"] = np.searchsorted(edges, p.step, side="right") - 1
    g = p.groupby("bin")
    out = g[[k for k, _, _ in keys] + ["loss"]].mean()
    out["mid"] = np.sqrt(g.step.min() * g.step.max())
    return out, keys, last


def panel(ax, binned, keys, title, last):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.stackplot(binned.mid, *[binned[k] for k, _, _ in keys], labels=[n for _, n, _ in keys],
                 colors=[h for _, _, h in keys], edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(1, last)
    ticks = [t for t in (1, 10, 100, 1_000, 10_000, 100_000) if t <= last]
    ax.set_xticks(ticks, [f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks])
    ax.set_ylim(0, None)
    ax.set_xlabel("Training step (log scale)", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper right", frameon=False, fontsize=9, labelcolor=INK)


def main():
    a, ka, sa = parts(EXP / "results" / "run3", "timestral_dhf8_align", "align")
    j, kj, sj = parts(EXP / "results" / "run4", "timestral_dhf8_tau03", "joint")
    last = max(sa, sj)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    panel(axes[0], a, ka, f"Timestral backbone, L_align, horizons 1 to 8 (to step {sa // 1000}k)", last)
    panel(axes[1], j, kj, f"Timestral backbone, joint loss tau 0.3, horizons 1 to 8 (to step {sj // 1000}k)", last)
    axes[0].set_ylabel("Weighted part of the loss", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(EXP / "plots" / "loss_parts.png", dpi=150)


if __name__ == "__main__":
    main()
