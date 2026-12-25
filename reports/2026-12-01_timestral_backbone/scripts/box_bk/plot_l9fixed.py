"""cf#513, 2026-12-25 (run_box_bk_l9fixed_brief.md): 2 figures of [L9-Fixed] against [L9] (the user: "We will check that on the
trajectory it's quickly bellow the broken L9"). Static PNG, the first 3 slots of the default palette of the dataviz skill.
  1. scores_l9fixed.png: GM-MASE and GM-CRPS (97 configs) at the stops 10k, 20k, 40k for the 3 contexts, [L9-Fixed], [L9] and
     [E+Lrep], with the noise band of the report around [L9] (0.0186 GM-MASE, 0.0105 GM-CRPS).
  2. losses_l9fixed.png: the means of L_align and of SIGReg on h in blocks of 1,000 steps, [L9-Fixed] and [L9] (the elisa copies of
     the losses CSV files).
    python3 plot_l9fixed.py <results folder of the report> <output folder>
"""
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CF = "/home/jupyter/cf_runs/cf-513"
RUN = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k"
L9 = "timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
EL = "timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
COLORS = {"[L9-Fixed]": "#257de0", "[L9]": "#f47230", "[E+Lrep]": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONTEXTS = {"ts": "context 32,768", "ts_c8192": "context 8,192", "ts_c1024": "context 1,024"}
NOISE = {"gm_mase": 0.0186, "gm_crps": 0.0105}
STOPS = (10, 20, 40, 80, 130)
POS = {k: i for i, k in enumerate(STOPS)}   # the stops at even places on the x axis


def scores(path, run):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["run"] == run and int(r["stop_k"]) in STOPS:
            out[(r["decode"], int(r["stop_k"]))] = r
    return out


def style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)


def fig_scores(res, out):
    data = {"[L9-Fixed]": scores(f"{res}/{RUN}/scores.csv", RUN), "[L9]": scores(f"{res}/{L9}/scores.csv", L9),
            "[E+Lrep]": scores(f"{res}/{EL}/scores.csv", EL)}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for i, (col, title) in enumerate((("gm_mase", "GM-MASE"), ("gm_crps", "GM-CRPS"))):
        for j, (label, ctx) in enumerate(CONTEXTS.items()):
            ax = axes[i][j]
            style(ax)
            ends = []
            ref = [(k, float(data["[L9]"][(label, k)][col])) for k in STOPS if (label, k) in data["[L9]"]]
            if ref:
                ks, vs = zip(*ref)
                ax.fill_between([POS[k] for k in ks], [v - NOISE[col] for v in vs], [v + NOISE[col] for v in vs], color=COLORS["[L9]"],
                                alpha=0.12, linewidth=0)
            for name, rows in data.items():
                pts = [(k, float(rows[(label, k)][col])) for k in STOPS if (label, k) in rows]
                if not pts:
                    continue
                ks, vs = zip(*pts)
                ax.plot([POS[k] for k in ks], vs, color=COLORS[name], linewidth=2, marker="o", markersize=6.5,
                        markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
                if i == 0 and j == 0:
                    ends.append([name, POS[ks[-1]], vs[-1]])
            if ends:   # the end labels of the first panel, 6 % of the axis height apart at least (points of 2 runs can meet). Only a
                # line that reaches the last stop of the panel gets a label at its end: the legend names the other lines.
                last = max(e[1] for e in ends)
                ends = [e for e in ends if e[1] == last]
                lo, hi = ax.get_ylim()
                gap = 0.06 * (hi - lo)
                ends.sort(key=lambda e: e[2])
                for a, b in zip(ends, ends[1:]):
                    if b[2] - a[2] < gap:
                        b.append(a[2] + gap)
                for e in ends:
                    y = e[3] if len(e) > 3 else e[2]
                    ax.annotate(e[0], (e[1], e[2]), xytext=(e[1] + 0.12, y), textcoords="data", va="center", fontsize=9,
                                color=TEXT)
            ax.set_xticks(range(len(STOPS)))
            ax.set_xticklabels([f"{k}k" for k in STOPS])
            ax.set_xlim(-0.3, len(STOPS) - 0.3)
            if i == 0:
                ax.set_title(ctx, fontsize=10, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{title} (lower is better)", fontsize=9, color=TEXT2)
            if i == 1:
                ax.set_xlabel("the stop (training step, even places)", fontsize=9, color=TEXT2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, handlelength=2.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("[L9-Fixed] (Depth-muP) against [L9] and [E+Lrep]: GIFT-Eval, 97 configs. Band: [L9] ± the noise of the report",
                 fontsize=11, color=TEXT, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{out}/scores_l9fixed.png", dpi=130, facecolor="white")


def blocks(run):
    def start(path):
        m = re.search(r"_r(\d+)_losses\.csv$", path)
        return int(m.group(1)) if m else 1
    rows = {}
    for f in sorted(glob.glob(f"{CF}/{run}/checkpoints/{run}*_losses.csv"), key=start):
        if re.fullmatch(re.escape(run) + r"(_r\d+)?_losses\.csv", os.path.basename(f)):
            for r in csv.DictReader(open(f)):
                rows[int(r["step"])] = r
    out = {}
    for b in range(1, max(rows) // 1000 + 1):
        steps = range(b * 1000 - 999, b * 1000 + 1)
        if all(s in rows for s in steps):
            out[b] = {c: sum(float(rows[s][c]) for s in steps) / 1000 for c in ("l_align", "sigreg_h")}
    return out


def fig_losses(out):
    data = {"[L9-Fixed]": blocks(RUN), "[L9]": blocks(L9)}
    last = max(data["[L9-Fixed]"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, (col, title) in zip(axes, (("l_align", "L_align"), ("sigreg_h", "SIGReg on h"))):
        style(ax)
        first = 2 if col == "l_align" else 5   # SIGReg on h falls from about 2.7 at 1k: the axis starts at 5k
        for name, b in data.items():
            ks = [k for k in sorted(b) if first <= k <= max(last, 40)]
            ax.plot(ks, [b[k][col] for k in ks], color=COLORS[name], linewidth=2, label=name)
            if col == "l_align":   # the ends of the 2 lines sit apart here. In the SIGReg panel they meet: a legend there
                ax.annotate(name, (ks[-1], b[ks[-1]][col]), xytext=(6, 0), textcoords="offset points", va="center",
                            fontsize=9, color=TEXT)
        if col == "sigreg_h":
            ax.legend(frameon=False, fontsize=9, loc="upper right")
        ax.set_title(f"{title}: mean of each block of 1,000 steps" + (" (from 5k)" if col == "sigreg_h" else ""), fontsize=10,
                     color=TEXT)
        ax.set_xlabel("training step (thousands)", fontsize=9, color=TEXT2)
    fig.suptitle(f"[L9-Fixed] and [L9]: the training losses to step {last * 1000:,} (from 5k the batches differ)", fontsize=11,
                 color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{out}/losses_l9fixed.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    fig_scores(res, out)
    fig_losses(out)
    print(f"{out}/scores_l9fixed.png, {out}/losses_l9fixed.png")
