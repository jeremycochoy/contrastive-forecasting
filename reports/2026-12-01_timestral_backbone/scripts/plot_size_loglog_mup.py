"""The score-against-size figure of the scaling-law report (PR #524, plot_timestral_size.py), with each stop of the
2 muP runs and of their references ringed and named. [L9] is left out of the points and of the fitted laws. The
script reads files outside the repository: the scripts and data of /home/jupyter/cf_runs/timestral_curves. It writes
the figure into the plots folder next to its own folder.
    python3 plot_size_loglog_mup.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D  # noqa: E402

LOGLOG_SCRIPTS = Path("/home/jupyter/cf_runs/timestral_curves/scripts")
sys.path.insert(0, str(LOGLOG_SCRIPTS))
import plot_timestral_size as size_plot  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "plots" / "size_loglog_mup.png"
W = "timestral_w32768_"
LEFT_OUT = W + "d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k"
RINGED = [  # (name, run, hue, side of the name, legend text)
    ("[S64-muP-1.45M]", W + "d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k", "#008856",
     "left", "[S64-muP-1.45M]: [S64] at width 128, 4 heads of 32, muP based on [S64] (1.45M)"),
    ("[S128]", W + "d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#e66101",
     "right", "[S128]: [S64] at width 128, 8 heads of 16, no muP (1.45M)"),
    ("[E+Lrep]", W + "d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k", "#f329f3",
     "left", "[E+Lrep]: 6 + 6 layers, width 256 (11.5M)"),
    ("[L9-Fixed]", W + "d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k", "#0072b2",
     "right", "[L9-Fixed]: [E+Lrep] at 9 + 9 layers, Depth-muP based on [E+Lrep] (17.0M)"),
]
INK = "#191919"
captured = {}


def runs_without_left_out():
    return [run for run in original_runs() if run["name"] != LEFT_OUT]


def capture_positions(runs):
    captured["runs"] = {run["name"]: run for run in runs}
    captured["x_of"] = original_positions(runs)
    return captured["x_of"]


def ring_run(axis, name, run, hue, side, metric):
    x, scores = captured["x_of"][run], captured["runs"][run][metric]
    for edge, width, order in (("white", 3.8, 5), (hue, 2.0, 6)):
        axis.scatter([x] * len(scores), scores, s=135, facecolors="none", edgecolors=edge, linewidths=width, zorder=order)
    best = scores.min()
    axis.annotate(f"{name} {best:.3f}", (x, best), textcoords="offset points", xytext=(-13 if side == "left" else 13, 0),
                  ha="right" if side == "left" else "left", va="center", fontsize=8.5, color=INK, zorder=7,
                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def style_and_ring(axis, x_values, sizes):
    original_style(axis, x_values, sizes)
    figure = axis.figure
    for panel, metric in zip(figure.axes[:2], size_plot.METRICS):
        for name, run, hue, side, _ in RINGED:
            ring_run(panel, name, run, hue, side, metric)
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor=hue, markersize=10,
                      markeredgewidth=2.0, label=text) for _, _, hue, _, text in RINGED]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.97, 0.89), frameon=False, fontsize=9,
                  title="Ringed: each stop of the run; the number is its lowest score", title_fontsize=9)


original_runs = size_plot.scored_runs
original_positions = size_plot.sideways_positions
original_style = size_plot.style_size_axis
size_plot.scored_runs = runs_without_left_out
size_plot.sideways_positions = capture_positions
size_plot.style_size_axis = style_and_ring
size_plot.OUT = OUT

if __name__ == "__main__":
    size_plot.main()
