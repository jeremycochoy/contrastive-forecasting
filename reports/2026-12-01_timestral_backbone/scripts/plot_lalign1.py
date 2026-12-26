"""cf#528: 3Sphere and 3Clean with L_align at 1 (--align-weight 0.25) against the same runs at L_align 40 and [S64]
(EMA teacher). Scores at the context 32,768, the scale of h before the sphere, the cosine of the forecast with h, and
2 cosines of h, by stop. The script reads files outside the repository: /home/jupyter/cf_runs/cf-528. It imports
plot_3clean.py and plot_runs_528.py from its own folder. The 2 modules are copies of
/home/jupyter/cf_runs/cf-528/report_figures/, and the copies stay the same.
    python3 plot_lalign1.py
"""
import csv
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_3clean import R3CLEAN, RESIDUAL_FILES, clean_cosines, draw  # noqa: E402
from plot_runs_528 import CF, box_scores, cosines, scores  # noqa: E402

LALIGN1 = {"run3sphere_lalign1": "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_"
                                 "sigregt1_sigregbatch1_sigregressphere1_b64_fb64_d2z80k",
           "run3clean_lalign1": "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_lalign1_sigregh0_"
                                "sigregt1_sigregbatch1_sigregresprespherec073_sigregf1_b64_fb64_d2z80k"}
MEASURES = CF / "c_measure" / "lalign1" / "logs"
ARMS = [("[S64]: EMA teacher", "S64", "#3b4cc0", "-", "o"),
        ("3Sphere, L_align 40", "run3b", "#b8860b", "--", "v"),
        ("3Sphere, L_align 1", "run3sphere_lalign1", "#008856", "-", "s"),
        ("3Clean, L_align 40", "run3clean", "#d62728", "--", "X"),
        ("3Clean, L_align 1", "run3clean_lalign1", "#f329f3", "-", "D")]


def scores_32768(run):
    out = {}
    for path in glob.glob(str(CF / run / "results" / f"score_{run}_*k_ts_*.txt")):
        stop = re.search(r"_(\d+)k_ts_[0-9a-f]{8}\.txt$", path)
        if stop:
            text = open(path).read()
            out[int(stop[1])] = tuple(float(re.search(rf"GM-{m} \(97 configs\): ([\d.]+)", text)[1])
                                      for m in ("MASE", "CRPS"))
    return out


ON_SPHERE_FILES = ["c_measure/sphere/residual_variance.csv"]


def cosine_of(row, on_sphere, old):
    if row.get("cos_h_f"):
        return float(row["cos_h_f"])
    return 1 - float(row["r_sq_per_coordinate"]) / 2 if on_sphere else old


def residual_rows():
    out = {}
    for pattern in RESIDUAL_FILES + ON_SPHERE_FILES + [str(MEASURES.relative_to(CF) / "residual_variance_*.csv")]:
        for path in sorted(glob.glob(str(CF / pattern))):
            for r in csv.DictReader(open(path)):
                old = out.setdefault(r["run"], {}).get(int(r["stop_k"]), (None, None))
                cos = cosine_of(r, pattern in ON_SPHERE_FILES, old[1])
                out[r["run"]][int(r["stop_k"])] = (float(r["h_sq_per_coordinate"]), cos)
    return out


def lalign1_cosines():
    out = {key: {} for key in LALIGN1}
    for path in glob.glob(str(MEASURES / "latent_position_*.csv")):
        for r in csv.DictReader(open(path)):
            out[r["run"]][int(r["stop_k"])] = (float(r["across_same_patch"]), float(r["within_lag1"]))
    return out


def series():
    sc, co, res = scores(), cosines(), residual_rows()
    sc["run3clean"], co["run3clean"] = box_scores(R3CLEAN, "0ba21599"), clean_cosines()
    co.update(lalign1_cosines())
    sc.update({key: scores_32768(run) for key, run in LALIGN1.items()})
    out = {}
    for _, key, *_ in ARMS:
        r = res.get(key, {})
        out[key] = [sc.get(key, {}), {k: v[0] for k, v in r.items()},
                    {k: v[1] for k, v in r.items() if v[1] is not None}, co.get(key, {})]
    return out


def style(axes):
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


def main():
    data = series()
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    for label, key, hue, ls, mk in ARMS:
        scs, scale, cos_f, cos_h = data[key]
        for ax, points in zip(axes.flat, ({k: v[0] for k, v in scs.items()}, {k: v[1] for k, v in scs.items()}, scale,
                                          cos_f, {k: v[0] for k, v in cos_h.items()}, {k: v[1] for k, v in cos_h.items()})):
            draw(ax, points, label, hue, ls, mk)
    style(axes)
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10.5)
    fig.suptitle("L_align at 1 against L_align 40: 3Sphere, 3Clean and [S64] (3 + 3 layers, width 64)", x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = Path(__file__).with_name("lalign1.png")
    fig.savefig(out, dpi=100)
    print(out)
    for key, (scs, scale, cos_f, cos_h) in data.items():
        print(key, "scores", sorted(scs), "scale", sorted(scale), "cos_f", sorted(cos_f), "cos_h", sorted(cos_h))


if __name__ == "__main__":
    main()
