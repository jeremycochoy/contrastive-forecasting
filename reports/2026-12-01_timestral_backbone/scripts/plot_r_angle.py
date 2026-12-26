"""cf#528: the angle between sphere(h(t+1)) and the forecast f(t), by stop, for 3Sphere and for the EMA teacher runs
[S64], [E+Lrep] and [F+Lrep]. Both vectors are on the unit sphere, so |r|^2 = 2 - 2 cos. The dashed line is the
target of SIGReg on r in 3Sphere: r ~ N(0, c/K) per coordinate with c = 0.72, thus |r|^2 = 0.72 on average.
The script reads files outside the repository: /home/jupyter/cf_runs/cf-528.
    python3 plot_r_angle.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CF = Path("/home/jupyter/cf_runs/cf-528")
FILES = ["runner3b/logs/residual_variance_ref.csv", "runner3b/logs/residual_variance_ref2.csv",
         "c_measure/sphere/residual_variance.csv",
         "runner3b/logs/residual_variance.csv", "runner3b/logs/residual_variance_between.csv",
         "c_measure/3sphere/logs/residual_variance.csv"]
ARMS = [("3Sphere: no teacher, r on the sphere", "run3b", "#b8860b", "v"),
        ("[S64]: EMA teacher, width 64", "S64", "#3b4cc0", "o"),
        ("[E+Lrep]: EMA teacher, width 256", "E+Lrep", "#f329f3", "d"),
        ("[F+Lrep]: EMA teacher, width 512", "F+Lrep", "#008856", "s")]
TARGET_C = 0.72
X_SHIFT = {"E+Lrep": 0.93, "F+Lrep": 1.07}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def angle_degrees(r_sq_total):
    return math.degrees(math.acos(1 - r_sq_total / 2))


def angles_by_run():
    values = defaultdict(lambda: defaultdict(list))
    for name in FILES:
        for row in csv.DictReader(open(CF / name)):
            values[row["run"]][int(row["stop_k"])].append(float(row["r_sq_per_coordinate"]))
    return {run: {k: angle_degrees(sum(v) / len(v)) for k, v in sorted(stops.items())}
            for run, stops in values.items()}


def main():
    angles = angles_by_run()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axhline(angle_degrees(TARGET_C), color=INK2, linestyle="--", linewidth=1.2)
    ax.text(1.05, angle_degrees(TARGET_C) + 1.2, f"target of SIGReg on r: c = {TARGET_C} gives {angle_degrees(TARGET_C):.0f}°",
            color=INK2, fontsize=9)
    for label, run, color, marker in ARMS:
        stops = angles[run]
        steps = [k * X_SHIFT.get(run, 1) for k in stops]
        ax.plot(steps, list(stops.values()), color=color, marker=marker, markersize=8, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 40, 80], ["1k", "5k", "10k", "20k", "40k", "80k"])
    ax.set_xlim(0.85, 95)
    ax.set_ylim(0, 90)
    ax.set_xlabel("Training stop (log scale)", color=INK2)
    ax.set_ylabel("Angle between sphere(h(t+1)) and f(t), degrees\n(0 = exact forecast)", color=INK2)
    ax.set_title("How far the forecast is from the next latent, on the sphere", color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    out = Path(__file__).with_name("r_angle.png")
    fig.savefig(out, dpi=140)
    print(out)
    for run, stops in angles.items():
        print(run, {k: round(a, 1) for k, a in stops.items()})


if __name__ == "__main__":
    main()
