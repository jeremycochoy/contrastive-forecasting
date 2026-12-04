"""The 2 figures of the contrastive loss runs with a lower weight on SIGReg on e.

    python3 plot_w4096_weights.py   # from reports/2026-12-01_timestral_backbone/scripts/

Each run is named by its weights: contrastive loss / SIGReg on e / SIGReg on h.

1. plots/scores_w4096.png: GM-MASE and GM-CRPS at the full context (decode b4, all 97 configurations)
   of the window 4,096 runs, with the 2 Timestral-5M levels of results/timestral_refs.csv. The scores
   come from results/scores.csv, and from results/<run>/scores.csv for the 2 new runs. A new run
   without scores gets no line yet.
2. plots/loss_parts_w4096_weights.png: the weighted parts of the training loss of the 3 contrastive
   loss runs, averaged in bins on a logarithmic step scale. The y axis of the last panel is 1/4 of
   the other panels, because its loss is the loss of the 4 / 0.1 / 1 run divided by 4.

The 2 new hues keep an OKLab Delta E x 100 of at least 15 (normal vision) and 8 (CVD) against the
4 other hues of the scores figure and against each other (results/palette_w4096_weights.txt).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                   # reports/2026-12-01_timestral_backbone
RES = EXP / "results"
sys.path.insert(0, str(HERE))
import plot_loss_parts as LP  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

LINES = [  # (scores csv, run, legend name, hue, marker)
    (RES / "scores.csv", "timestral_w4096_align", "L_align, horizons 1 to 32, window 4,096", "#040f93", "*"),
    (RES / "scores.csv", "timestral_w4096_tau03", "4 / 1 / 1 (reference)", "#5c0c58", "p"),
    (RES / "timestral_w4096_tau03_sigrege01" / "scores.csv", "timestral_w4096_tau03_sigrege01",
     "4 / 0.1 / 1 (stopped after step 28,600)", "#009999", ">"),
    (RES / "timestral_w4096_tau03_cw1" / "scores.csv", "timestral_w4096_tau03_cw1",
     "1 / 0.025 / 0.25", "#c85f00", "<"),
]
PARTS = [  # (results folder, file stem, weights, panel title, the switch line of the reference)
    ("run6", "timestral_w4096_tau03", (4, 1, 1), "4 / 1 / 1 (reference)", True),
    ("timestral_w4096_tau03_sigrege01", "timestral_w4096_tau03_sigrege01", (4, 0.1, 1), "4 / 0.1 / 1", False),
    ("timestral_w4096_tau03_cw1", "timestral_w4096_tau03_cw1", (1, 0.025, 0.25),
     "1 / 0.025 / 0.25 (y axis: 1/4)", False),
]
METRICS = [("mase", "GM-MASE"), ("crps", "GM-CRPS")]


def times(w, name):
    return name if w == 1 else f"{w:g} × {name}"


def loss_parts(folder, stem, weights):
    """(binned weighted parts, stack keys, last step) of one run, checked against its logged loss."""
    c, w_e, w_h = weights
    d = LP.read_run(RES / folder, stem)
    p = pd.DataFrame({"step": d.step, "joint": c * d.l_joint, "sigreg_e": w_e * d.sigreg_e,
                      "sigreg_h": w_h * d.sigreg_h, "loss": d.loss})
    keys = [("joint", times(c, "contrastive loss, tau 0.3") if c != 1 else "Contrastive loss, tau 0.3", "#f9d60c"),
            ("sigreg_e", times(w_e, "SIGReg on e"), "#00a0c8"), ("sigreg_h", times(w_h, "SIGReg on h"), "#7ce0a3")]
    rel = ((p[["joint", "sigreg_e", "sigreg_h"]].sum(axis=1) - p.loss).abs() / p.loss.abs()).max()
    assert rel < 1e-4, (stem, rel)
    last = int(p.step.max())
    edges = np.unique(np.round(np.geomspace(1, last + 1, 90)).astype(int))
    p["bin"] = np.searchsorted(edges, p.step, side="right") - 1
    g = p.groupby("bin")
    out = g[["joint", "sigreg_e", "sigreg_h", "loss"]].mean()
    out["mid"] = np.sqrt(g.step.min() * g.step.max())
    print(f"{stem}: to step {last}, largest |sum - loss| / loss {rel:.1e}")
    return out, keys, last


def loss_figure():
    parts = [loss_parts(folder, stem, w) for folder, stem, w, _, _ in PARTS]
    switch = LP.switch_step(RES / PARTS[0][0], PARTS[0][1])
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 4.8))
    fig.suptitle("The weighted parts of the training loss: the contrastive loss tau 0.3 at window 4,096, "
                 "the weights contrastive loss / SIGReg on e / SIGReg on h", x=0.01, ha="left", color=LP.INK,
                 fontsize=12.5)
    top = max(p[0][["joint", "sigreg_e", "sigreg_h"]].sum(axis=1).max() for p in parts[:2]) * 1.05
    xmax = parts[0][2]
    for i, (ax, (binned, keys, last), (_, _, _, title, has_switch)) in enumerate(zip(axes, parts, PARTS)):
        LP.panel(ax, binned, keys, f"{title}, to step {last / 1000:.1f}k", xmax, switch if has_switch else None)
        ax.set_ylim(0, top / 4 if i == 2 else top)
    axes[0].set_ylabel("Weighted part of the loss", color=LP.INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(EXP / "plots" / "loss_parts_w4096_weights.png", dpi=150)


def scores_figure():
    levels = pd.read_csv(SC.TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    runs = []
    for path, run, name, hue, marker in LINES:
        s = pd.read_csv(path, dtype={"score_sha": str})
        s = s[(s.run == run) & (s.decode == "b4")].sort_values("stop_k")
        if s.empty:
            print(f"{run}: no scores yet, no line")
            continue
        runs.append((s, name, hue, marker))
    stops = sorted({int(k) for s, _, _, _ in runs for k in s.stop_k})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    fig.suptitle("The contrastive loss tau 0.3 at window 4,096: the weights contrastive loss / "
                 "SIGReg on e / SIGReg on h", x=0.01, ha="left", color=SC.INK, fontsize=12.5)
    for ax, (metric, label) in zip(axes, METRICS):
        SC.style(ax)
        for key, name, hue in SC.LEVELS:
            ax.axhline(levels[(key, "all", metric)], color=hue, linewidth=1.2, linestyle=(0, (5, 3)),
                       label=name, zorder=1)
        for s, name, hue, marker in runs:
            ax.plot(s.stop_k, s[f"gm_{metric}"], color=hue, marker=marker, markersize=6, linewidth=1.8,
                    label=name, zorder=3)
        ax.set_xticks(stops, [f"{k}k" for k in stops])
        ax.set_title(f"{label}, all 97 configurations, full context", color=SC.INK, fontsize=10.5, loc="left")
        ax.set_xlabel("Training step", color=SC.INK2, fontsize=9)
    axes[0].set_ylabel("Lower is better", color=SC.INK2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for _, n, _, _ in runs] + [labels.index(n) for _, n, _ in SC.LEVELS]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.705, 0.86), frameon=False, fontsize=9, labelcolor=SC.INK)
    fig.tight_layout(rect=(0, 0, 0.70, 0.94))
    fig.savefig(EXP / "plots" / "scores_w4096.png", dpi=150)


if __name__ == "__main__":
    loss_figure()
    scores_figure()
