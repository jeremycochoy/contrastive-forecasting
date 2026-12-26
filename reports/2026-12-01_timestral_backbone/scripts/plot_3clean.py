"""cf#528: 3Clean (r = h(t+1) - sg(f(t)) before the sphere, SIGReg on f before the sphere) against 3Sphere (r on the
sphere), run 3 (r off the sphere, no SIGReg on f) and [S64] (EMA teacher). Scores at the context 32,768, the scale of h
before the sphere, the cosine of the forecast with h, and 2 cosines of h, by stop.
The script reads files outside the repository: /home/jupyter/cf_runs/cf-528.
    python3 plot_3clean.py
"""
import csv
import glob
from pathlib import Path

import matplotlib.pyplot as plt

from plot_runs_528 import CF, box_scores, cosines, scores

R3CLEAN = ("timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_"
           "sigregresprespherec073_sigregf1_b64_fb64_d2z80k")
ARMS = [("[S64]: EMA teacher", "S64", "#3b4cc0", "-", "o"),
        ("run 3: no teacher, r off the sphere", "run3", "#1b9e77", "-.", "D"),
        ("3Sphere: no teacher, r on the sphere", "run3b", "#b8860b", "--", "v"),
        ("3Clean: no teacher, r before the sphere, SIGReg on f before the sphere", "run3clean", "#d62728", "-", "X")]
RESIDUAL_FILES = ["runner3/logs/residual_variance.csv", "runner3b/logs/residual_variance*.csv",
                  "c_measure/3sphere/logs/residual_variance.csv", "c_measure/3clean/logs/residual_variance_*.csv"]


def residual_rows():
    """{run: {stop k: (mean square of h per coordinate before the sphere, cos(sphere(h), f) or None)}}."""
    out = {}
    for pattern in RESIDUAL_FILES:
        for path in sorted(glob.glob(str(CF / pattern))):
            for r in csv.DictReader(open(path)):
                cos = r.get("cos_h_f")
                old = out.setdefault(r["run"], {}).get(int(r["stop_k"]), (None, None))
                out[r["run"]][int(r["stop_k"])] = (float(r["h_sq_per_coordinate"]), float(cos) if cos else old[1])
    return out


def clean_cosines():
    rows = {}
    for path in glob.glob(str(CF / "c_measure/3clean/logs/latent_position_*.csv")):
        for r in csv.DictReader(open(path)):
            rows[int(r["stop_k"])] = (float(r["across_same_patch"]), float(r["within_lag1"]))
    return rows


def series():
    sc, co, res = scores(), cosines(), residual_rows()
    sc["run3clean"], co["run3clean"] = box_scores(R3CLEAN, "0ba21599"), clean_cosines()
    out = {}
    for _, key, *_ in ARMS:
        r = res.get(key, {})
        out[key] = [sc.get(key, {}), {k: v[0] for k, v in r.items()}, {k: v[1] for k, v in r.items() if v[1] is not None},
                    co.get(key, {})]
    return out


def draw(ax, points, label, hue, ls, mk):
    ks = sorted(points)
    if ks:
        ax.plot(ks, [points[k] for k in ks], color=hue, ls=ls, marker=mk, lw=2, ms=7, label=label)


def main():
    data = series()
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    for label, key, hue, ls, mk in ARMS:
        scs, scale, cos_f, cos_h = data[key]
        draw(axes[0, 0], {k: v[0] for k, v in scs.items()}, label, hue, ls, mk)
        draw(axes[0, 1], {k: v[1] for k, v in scs.items()}, label, hue, ls, mk)
        draw(axes[0, 2], scale, label, hue, ls, mk)
        draw(axes[1, 0], cos_f, label, hue, ls, mk)
        draw(axes[1, 1], {k: v[0] for k, v in cos_h.items()}, label, hue, ls, mk)
        draw(axes[1, 2], {k: v[1] for k, v in cos_h.items()}, label, hue, ls, mk)
    titles = ["GM-MASE, context 32,768 (lower is better)", "GM-CRPS, context 32,768 (lower is better)",
              "scale of h before the sphere\n(mean square per coordinate; SIGReg target 1)",
              "cosine of sphere(h(t+1)) with the forecast f(t)\n(1 = the forecast gives the direction of h)",
              "cosine of h: 2 series at the same patch\n(1 = the same h for all series)",
              "cosine of h: 1 series, lag of 1 patch\n(1 = h does not change over time)"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("step (thousands)")
        ax.grid(color="#ececec")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 2].axhline(1.0, color="#888888", lw=1, ls=(0, (2, 2)))
    for ax in axes[1]:
        ax.set_ylim(-0.1, 1.05)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("3Clean against 3Sphere, run 3 and [S64] (3 + 3 layers, width 64)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = Path(__file__).with_name("3clean_vs_3sphere.png")
    fig.savefig(out, dpi=100)
    print(out)
    print({k: [sorted(p) for p in v] for k, v in data.items()})


if __name__ == "__main__":
    main()
