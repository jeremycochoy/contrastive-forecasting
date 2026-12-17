"""GM-MASE and GM-CRPS at each stop: all 97 configurations, then each term. One row for each metric.

    python3 plot_scores_terms.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_by_term.png and results/scores_by_term.csv: the B4 scores at the full context of each
run (context "full"), then the B4 scores with --context 1024 of the runs that have them (context "1024").
The figure shows the scores at the context of 1,024 values: the full context of the window-1,024 runs and of
our backbone, and the context "1024" (decode b4_c1024) of the 2 window-4,096 runs. The 2 Timestral-5M levels
have the context of 8,192 values (results/timestral_refs.csv). In the 2 panels of all 97 configurations, a band
extends one noise threshold above and below the dark green line (the mean of its 2 seeds, context 1,024). The column
score_code gives the code (sha8) of each score of #513. The references of #486 have no code. The lines
of #513 use the B4 decode, the decode of the references. Horizons 1 to 4: the query tokens of rounds 1 and 2
(stopped runs). Horizons 1 to 8: the query tokens in blocks of 1 to 8 patches (round 3). Horizons 1 to 32, window 4,096:
the same design on rows of 4,096 values, in blocks of 1 to 32 patches (round 4, the full context, decode b4). The scores
with --context 1024 stay in results/scores.csv as decode b4_c1024. The 2 horizontal lines come from
results/timestral_refs.csv: the released Timestral-5M and the Timestral-5M training on the composite mix with cooldown, 166k steps
(results/timestral_refs.csv: composite_lr1e-3_cool20-step166000), both scored in value space with the same seasonal naive.

The per-term scores of the references come from their per-configuration scores over the seasonal
naive, as summary() of score.py computes them. The script checks that the 97-configuration values
give step4_scores.csv again.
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
REPO = EXP.parent.parent
RUN_SCORES = EXP / "results" / "scores.csv"
REF_DIR = REPO / "reports" / "2026-11-28_reconstruction_head" / "results"
NAIVE = REPO / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
TIMESTRAL_REFS = EXP / "results" / "timestral_refs.csv"
LEVELS = [  # (key, legend name, hue): the horizontal lines
    ("released", "Released Timestral-5M", "#191919"),
    ("best", "Timestral-5M, composite mix with cooldown, 166k steps\n(value space: forecasts the values)", "#257de0"),
]
NOISE = {"mase": 0.0186, "crps": 0.0105}  # the training-noise thresholds of the score table
BAND = "dark green ± noise threshold"  # around the dark green line, in the "all 97 configurations" panels only
RUNS = {"timestral_align": "timestral_query_align", "timestral_tau": "timestral_query_tau03",
        "timestral_dhf8_align": "timestral_dhf8_align", "timestral_dhf8_tau": "timestral_dhf8_tau03",
        "timestral_w4096_align": "timestral_w4096_align", "timestral_w4096_tau": "timestral_w4096_tau03"}
STOPS = [10, 25, 50, 75, 100]
CONTEXT_1024 = ("timestral_w4096_align", "timestral_w4096_tau")  # drawn with decode b4_c1024 (--context 1024)
TERMS = [("all", "all 97 configurations"), ("short", "short term (55)"), ("medium", "medium term (21)"),
         ("long", "long term (21)")]
METRICS = [("mase", "GM-MASE"), ("crps", "GM-CRPS")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GREEN = "#008a17"
REF_RUNS = {"seed1": "Reference, seed 1", "seed2": "Reference, seed 2",  # series names of step4_scores.csv
            # "Joint loss" is the stored series name in that CSV. The figures and the text write "contrastive loss".
            "tau": "Joint loss, tau 0.3 (6+6, width 320)", "nodk": "No DropKey", "notse": "No time-scale embedding"}
LINES = [  # (key, legend name, hue, marker). The 4 hues of the Timestral lines: the validator of the
    # dataviz skill gives a worst OKLab Delta E of 8.3 (CVD, red to green, with distinct markers) and
    # 18.1 (normal vision, red to magenta) to each other and to the other 6 hues. The 2 hues of window 4,096:
    # a worst Delta E of 10.6 (CVD) and 18.7 (normal vision) to each other and to all other lines
    # (results/palette_w4096.txt). They are darker than the lightness band of the validator, as the black line.
    ("timestral_w4096_align", "L_align, horizons 1 to 32, window 4,096", "#040f93", "*"),
    ("timestral_w4096_tau", "Contrastive loss 4 / 1 / 1, tau 0.3,\nhorizons 1 to 32, window 4,096", "#5c0c58", "p"),
    ("timestral_dhf8_align", "L_align, horizons 1 to 8", "#ec4647", "X"),
    ("timestral_dhf8_tau", "Contrastive loss tau 0.3, horizons 1 to 8", "#bb1891", "h"),
    ("timestral_align", "L_align, horizons 1 to 4", "#fb8ad8", "s"),
    ("timestral_tau", "Contrastive loss tau 0.3, horizons 1 to 4", "#7c3f11", "o"),
    ("green", "L_align (dark green)", GREEN, "D"),
    ("tau", "Contrastive loss, tau 0.3", "#6a4ce2", "^"),
    ("nodk", "L_align, no DropKey", "#f2a600", "v"),
    ("notse", "L_align, no time-scale embedding", "#00b894", "P"),
]


def naive_table(path):
    n = pd.read_csv(path)
    return pd.DataFrame({"config": n.dataset, "sn_mase": n["eval_metrics/MASE[0.5]"],
                         "sn_crps": n["eval_metrics/mean_weighted_sum_quantile_loss"]})


def reference_scores(ref_dir, naive):
    """{key: {(term, metric): [value at each stop]}}, checked against step4_scores.csv."""
    step4 = pd.read_csv(ref_dir / "step4_scores.csv")
    out = {}
    for key, series in REF_RUNS.items():
        run = step4[step4.series == series].run.iloc[0]
        d = pd.read_csv(ref_dir / "step4_per_config" / f"{run}.csv").merge(naive, on="config")
        d = d[d.sn_mase > 0]
        d["mase"], d["crps"] = np.log(d.mase / d.sn_mase), np.log(d.crps / d.sn_crps)
        d["term"] = d.config.str.rsplit("/", n=1).str[1]
        vals = {}
        for term, _ in TERMS:
            part = d if term == "all" else d[d.term == term]
            gm = np.exp(part.groupby("stop_k")[["mase", "crps"]].mean())
            for metric, _ in METRICS:
                vals[(term, metric)] = [gm[metric].get(k, np.nan) for k in STOPS]
        check = step4[step4.series == series].set_index("stop_k")
        for metric, _ in METRICS:
            diff = np.nanmax(np.abs(np.array(vals[("all", metric)]) - [check[f"gm_{metric}"].get(k, np.nan) for k in STOPS]))
            assert diff < 1e-5, (series, metric, diff)
        n = d.groupby("stop_k").size()
        print(f"{key}: configs per stop {sorted(set(n))}, 97-config values match step4_scores.csv")
        out[key] = vals
    out["green"] = {k: list((np.array(out["seed1"][k]) + np.array(out["seed2"][k])) / 2) for k in out["seed1"]}
    return out


def run_scores(path, run, decode="b4"):
    """({(term, metric): [value at each stop]}, [score code at each stop]) of one decode label of the run."""
    s = pd.read_csv(path, dtype={"score_sha": str})
    s = s[(s.run == run) & (s.decode == decode)].set_index("stop_k")
    col = lambda term, metric: f"gm_{metric}" if term == "all" else f"{term}_gm_{metric}"
    vals = {(t, m): [s[col(t, m)].get(k, np.nan) for k in STOPS] for t, _ in TERMS for m, _ in METRICS}
    return vals, [s.score_sha.get(k, "") for k in STOPS]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def panel(ax, lines, term, metric, levels):
    style(ax)
    for key, name, hue in LEVELS:
        level = levels[(key, term, metric)]
        ax.axhline(level, color=hue, linewidth=1.2, linestyle=(0, (5, 3)), label=name, zorder=1)
    if term == "all":  # the noise band of the comparison: around dark green, the mean of its 2 seeds
        green = np.array(lines["green"][(term, metric)], dtype=float)
        ax.fill_between(STOPS, green - NOISE[metric], green + NOISE[metric], color=GREEN, alpha=0.13,
                        linewidth=0, label=BAND, zorder=0)
    for key, name, hue, marker in LINES:
        y = np.array(lines[key][(term, metric)], dtype=float)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        top = 4 if key.startswith(("timestral_dhf8", "timestral_w4096")) else 3  # rounds 3 and 4 on top
        ax.plot(np.array(STOPS)[ok], y[ok], color=hue, marker=marker, markersize=5, linewidth=1.5, label=name, zorder=top)
    s1, s2 = (np.array(lines[s][(term, metric)], dtype=float) for s in ("seed1", "seed2"))
    for x, a, b in zip(STOPS, s1, s2):
        ax.plot([x, x], [a, b], color=GREEN, linewidth=0.9, zorder=2)
    ax.plot(STOPS + STOPS, list(s1) + list(s2), linestyle="none", marker="D", markersize=4, markerfacecolor="white",
            markeredgecolor=GREEN, markeredgewidth=1.0, label="L_align, each seed", zorder=2)
    ax.set_xticks(STOPS, [f"{k}k" for k in STOPS])


def main():
    lines = reference_scores(REF_DIR, naive_table(NAIVE))
    levels = pd.read_csv(TIMESTRAL_REFS).set_index(["line", "term", "metric"]).gm.to_dict()
    codes = {}
    for key, run in RUNS.items():
        lines[key], codes[key] = run_scores(RUN_SCORES, run)
    rows = [(key, term, metric, k, v, "full", codes.get(key, [""] * len(STOPS))[i])
            for key, vals in lines.items() for (term, metric), ys in vals.items()
            for i, (k, v) in enumerate(zip(STOPS, ys)) if np.isfinite(v)]
    drawn = dict(lines)  # the lines of the figure: all at the context of 1,024 values
    for key, run in RUNS.items():  # --context 1024
        vals, code = run_scores(RUN_SCORES, run, "b4_c1024")
        rows += [(key, term, metric, k, v, "1024", code[i]) for (term, metric), ys in vals.items()
                 for i, (k, v) in enumerate(zip(STOPS, ys)) if np.isfinite(v)]
        if key in CONTEXT_1024:
            drawn[key] = vals
    pd.DataFrame(rows, columns=["line", "term", "metric", "stop_k", "gm", "context", "score_code"]).round(6).to_csv(
        EXP / "results" / "scores_by_term.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(18.6, 7.6))
    fig.suptitle("Scores at the context of 1,024 values: the Timestral backbone against our backbone, both at width 320", x=0.01,
                 ha="left", color=INK, fontsize=12)
    for r, (metric, label) in enumerate(METRICS):
        for c, (term, term_label) in enumerate(TERMS):
            ax = axes[r, c]
            panel(ax, drawn, term, metric, levels)
            ax.set_title(f"{label}, {term_label}", color=INK, fontsize=10.5, loc="left")
            if c == 0:
                ax.set_ylabel(f"{label}, lower is better", color=INK2, fontsize=9)
            if r == 1:
                ax.set_xlabel("Training step", color=INK2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    timestral = ("L_align, horizons 1 to 32, window 4,096", "Contrastive loss 4 / 1 / 1, tau 0.3,\nhorizons 1 to 32, window 4,096",
                 "L_align, horizons 1 to 8", "Contrastive loss tau 0.3, horizons 1 to 8", "L_align, horizons 1 to 4",
                 "Contrastive loss tau 0.3, horizons 1 to 4")
    # The teacher momentum of the 6 Timestral backbone runs: the EMA ramp 0.99995 to 1 (the default
    # --ema-schedule ramp). The report of 2026-11-28 gives no EMA schedule for the lines of our backbone.
    blocks = (("Timestral backbone · EMA ramp 0.99995 to 1", tuple(n for n in timestral if n in labels), 0.93),
              ("Our backbone", ("L_align (dark green)", BAND, "L_align, each seed", "Contrastive loss, tau 0.3",
                                "L_align, no DropKey", "L_align, no time-scale embedding"), 0.69),
              ("Timestral, value space, context 8,192", tuple(n for _, n, _ in LEVELS), 0.33))
    for title, names, top in blocks:
        idx = [labels.index(n) for n in names]
        fig.legend([handles[i] for i in idx], names, title=title, loc="upper left", bbox_to_anchor=(0.765, top),
                   frameon=False, fontsize=9, labelcolor=INK, title_fontsize=9.5, alignment="left")
    fig.tight_layout(rect=(0, 0, 0.76, 0.96))
    fig.savefig(EXP / "plots" / "scores_by_term.png", dpi=150)


if __name__ == "__main__":
    main()
