"""cf#513: the ablation at 80k in the style of the paper figure (reports/2026-11-27_paper_ablations/scripts/
plot_comparison.py): one dot for each run against the mean of the reference seeds ([E+Lrep]: seeds 1 and 2,
the contrastive reference: seeds 1, 2 and 3), the grey band = that mean plus and minus the noise of one
training (the seed gap: the highest score minus the lowest score of the reference seeds at 80k, the comparison point), and the certainty that
a run is worse: the share of 100,000 draws of the 23 GIFT-Eval datasets (with replacement, the M4 sets are
one dataset) in which its score is above the mean of the reference seeds. Context 32,768, all horizons.
The script reads seasonal_naive.csv from its own folder. It reads files outside the repository: the
per-configuration results in /home/jupyter/cf_runs/cf-513/<run>/eval/80k/, and the files that the docstring of
plot_scores_by_horizon.py lists.
    python3 plot_ablation_dots.py
"""
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_scores_by_horizon import BOXRES, C1_RUN, REF_C, REF_L, ours_points

OUT = Path(__file__).parent
NAIVE = OUT / "seasonal_naive.csv"
COLUMNS = {"mase": "eval_metrics/MASE[0.5]", "crps": "eval_metrics/mean_weighted_sum_quantile_loss"}
DRAWS, SEED, STOP = 100_000, 482, 80
ROW_HUE, REF_HUE, INK, BAND = "#257de0", "#8c8c8c", "#191919", "#e6e6e6"
# The labels take the words of the "Replaced by" column of the report tables.
L_ROWS = [("Data", "1", "No forked ARMA series", REF_L + "_ab01_noarma"),
          ("Data", "2", "No crossfade series", REF_L + "_ab02_nocrossfade"),
          ("Data", "3", "No mixup", REF_L + "_ab03_nomixup"),
          ("Input", "4", "EWMA normalisation", REF_L + "_ab04_ewma"),
          ("Input", "6", "GRU patch embedding", REF_L + "_ab06_gru"),
          ("Model", "7", "No sphere ([C+Lrep])",
           "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"),
          ("Model", "8", "No convolution", REF_L + "_ab08_noconv"),
          ("Model", "9", "DropKey, p = 0.1", REF_L + "_ab09_dropkey01"),
          ("Model", "10", "Dropout, p = 0.1, in the blocks", REF_L + "_ab10_dropout01"),
          ("Loss", "11", "Student targets", REF_L + "_ab11_noema"),
          ("Loss", "12", "No SIGReg on e", REF_L + "_ab12_nosigrege"),
          ("Loss", "13", "No SIGReg on h", REF_L + "_ab13_nosigregh"),
          ("Loss", "14", "No L_rep ([E])", "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"),
          ("Loss", "16", "Student targets and no L_rep", REF_L + "_ab16_noema_norep"),
          ("Loss", "17", "No SIGReg at all", REF_L + "_ab17_nosigreg"),
          ("Loss", "18", "Constant momentum 0.99995", REF_L + "_ab18_emaconst")]
C_ROWS = [("Model", "C4", "No sphere", REF_C + "_abC4_nosphere"),
          ("Loss", "C1", "No representation positive", C1_RUN),
          ("Loss", "C3", "Matched negatives, no representation positive", "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"),
          ("Loss", "C5", "Student targets", REF_C + "_abC5_noema"),
          ("Loss", "C6", "No SIGReg at all", REF_C + "_abC6_nosigreg"),
          ("Loss", "C7", "Constant momentum 0.99995", REF_C + "_abC7_emaconst")]


def dataset(config):
    name = config.split("/")[0]
    return "m4" if name.startswith("m4_") else name


def read(path):
    with open(path) as f:
        return {row["dataset"]: row for row in csv.DictReader(f)}


NAIVE_ROWS = read(NAIVE)
NAMES = sorted({dataset(c) for c in NAIVE_ROWS})
COUNTS = np.array([sum(dataset(c) == n for c in NAIVE_ROWS) for n in NAMES], float)


def results_path(run, k=STOP):
    """The 97 result rows of the run at the stop, context 32,768 (the folder ts_<sha>), or None."""
    hits = [p for p in sorted((BOXRES / run / "eval" / f"{k}k").glob("ts_*/gift_eval_results/all_results.csv"))
            if not p.parent.parent.name.startswith(("ts_c8192", "ts_c1024"))]
    return hits[-1] if hits else None


def log_sums(run, metric):
    """The sum of log(score / seasonal naive) over the configurations of each dataset, or None."""
    path = results_path(run)
    if path is None:
        return None
    rows, sums = read(path), dict.fromkeys(NAMES, 0.0)
    if set(rows) != set(NAIVE_ROWS):
        print(f"skip {run}: {len(rows)} configurations")
        return None
    for config, row in rows.items():
        sums[dataset(config)] += math.log(float(row[COLUMNS[metric]]) / float(NAIVE_ROWS[config][COLUMNS[metric]]))
    return np.array([sums[n] for n in NAMES])


def drawn(sums, weights):
    """The GM of a run in each draw (weights: one line per draw, one count per dataset)."""
    return np.exp((weights @ sums) / (weights @ COUNTS))


def noise(refs, metric):
    """The seed gap at 80k, the highest minus the lowest (the score files), or None before each seed has its 80k score."""
    points = [dict(ours_points(run, "ts", "all", metric)) for run in refs]
    values = [p[STOP] for p in points if STOP in p]
    return max(values) - min(values) if len(values) == len(refs) else None


def table(rows, refs, metric, weights):
    """(mean of the ref seeds, the ref values, certainty of each seed after seed 1, [(part, label, value, certainty)])."""
    sums = [log_sums(run, metric) for run in refs]
    have = [s for s in sums if s is not None]
    full = np.ones((1, len(NAMES)))
    values = [float(drawn(s, full)[0]) if s is not None else None for s in sums]
    drawn_refs = [drawn(s, weights) for s in have]
    mean_d = sum(drawn_refs) / len(drawn_refs)
    mean_v = sum(v for v in values if v is not None) / len(have)
    later = [float((d > drawn_refs[0]).mean()) for d in drawn_refs[1:]]
    lines = []
    for part, num, label, run in rows:
        s = log_sums(run, metric)
        if s is not None:
            lines.append((part, label, float(drawn(s, full)[0]), float((drawn(s, weights) > mean_d).mean())))
    return mean_v, values, later, lines


def draw(rows, refs, ref_name, metric, name, weights):
    mean_v, values, later, lines = table(rows, refs, metric, weights)
    band = noise(refs, metric)
    ys, y, last, labels = [], 0.0, None, []
    for part, label, _, _ in lines:
        y += 0.6 if part != last else 0.0
        if part != last:
            labels.append((y - 0.6 + 0.05, part, True))
        ys.append(y)
        labels.append((y, label, False))
        y, last = y + 1.0, part
    near = [v for _, _, v, _ in lines if v < mean_v + 0.2] + [v for v in values if v is not None]
    lo, hi = min(near) - 0.01, max(near) + 0.02
    fig, ax = plt.subplots(figsize=(10.5, 1.4 + 0.42 * (len(ys) + 3)))
    if band:
        ax.axvspan(mean_v - band, mean_v + band, color=BAND, zorder=0)
    ax.axvline(mean_v, color=REF_HUE, lw=1.6, zorder=1)
    markers = (("o", 7, REF_HUE), ("o", 10, "white"), ("D", 9, "white"))
    for seed, (v, (marker, ms, face)) in enumerate(zip(values, markers), start=1):
        if v is not None:
            ax.plot(v, -1.0, marker, mfc=face, mec=REF_HUE, ms=ms, mew=1.6)
            ax.annotate(str(seed), (v, -1.0), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=7, color=INK)
    for (part, label, v, cert), yy in zip(lines, ys):
        shown = min(v, hi)
        ax.plot([mean_v, shown], [yy, yy], color=ROW_HUE, lw=2, zorder=2)
        ax.plot(shown, yy, "o" if v <= hi else ">", color=ROW_HUE, ms=8, mec="white", zorder=3)
        if v > hi:
            ax.annotate(f"{v:.3f}", (hi, yy), xytext=(-38, 6), textcoords="offset points", fontsize=8, color=INK)
        outside = band is not None and abs(v - mean_v) > band
        ax.text(1.03, yy, f"{100 * cert:.1f} %", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                weight="bold" if outside else "normal", color=INK)
    if later:
        text = "\n".join(f"seed {i + 2} against seed 1: {100 * c:.0f} %" for i, c in enumerate(later))
        ax.text(1.03, -1.0, text, transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK)
    ax.text(1.03, -2.0, "certainty\nit is worse", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    seed_words = "seeds 1 and 2" if len(refs) == 2 else "seeds 1, 2 and 3"
    ticks = [(-1.0, f"Reference ({ref_name}), {seed_words}", False)] + labels
    ax.set_yticks([t for t, _, _ in ticks], [s for _, s, _ in ticks])
    for tick, (_, _, bold) in zip(ax.get_yticklabels(), ticks):
        tick.set_fontweight("bold" if bold else "normal")
    ax.set_ylim(max(ys) + 0.8, -2.6)
    ax.set_xlim(lo, hi + 0.004)
    ax.set_xlabel(f"GM-{metric.upper()} at 80k steps, context 32,768 (lower is better)", color=INK)
    ax.grid(axis="x", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)
    note = (f"grey band: ± the seed gap at 80k ({band:.4f}), the noise of one training · seed gap: the highest "
            f"score minus the lowest score of the {len(refs)} reference seeds"
            if band else "no grey band yet: a reference seed has no 80k score yet")
    fig.text(0.01, 0.026, note, fontsize=7.5, color=INK)
    fig.text(0.01, 0.008, f"certainty: the share of {DRAWS:,} draws of the 23 GIFT-Eval datasets, with replacement, in "
             "which the run is above the mean of the reference seeds · bold: outside the band", fontsize=7.5, color=INK)
    fig.suptitle(f"GM-{metric.upper()} of each ablation at 80k against the reference ({ref_name})",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.045, 0.88, 0.97))
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)
    print(OUT / name, f"({len(lines)} rows)")


def main():
    weights = np.random.default_rng(SEED).multinomial(len(NAMES), [1 / len(NAMES)] * len(NAMES), size=DRAWS)
    refs_l = [REF_L, REF_L + "_ab00_seed2"]
    refs_c = [REF_C, REF_C + "_abC0_seed2", REF_C + "_abC0_seed3"]
    for metric in ("mase", "crps"):
        draw(L_ROWS, refs_l, "[E+Lrep]", metric, f"dots_ablation_lalign_{metric}.png", weights)
        draw(C_ROWS, refs_c, "the contrastive loss with the sphere", metric,
             f"dots_ablation_contrastive_{metric}.png", weights)


if __name__ == "__main__":
    main()
