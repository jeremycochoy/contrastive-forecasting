"""The annex of frequency_family_head.md: the values of the score figures and of the forecast by horizon, as Markdown
tables.

The values come from the TSV files of results/. The points of plots/forecast_and_reconstruction.png come from the
functions of plot_green_scores.py, thus the table gives the same points as the figure.

Usage: python3 annex_tables.py > annex.md
"""
import csv
from pathlib import Path

import plot_green_scores as green

RESULTS = Path(__file__).resolve().parent.parent / "results"
HORIZONS = ["gm", "short", "medium", "long"]
HORIZON_HEADER = ["All 97 configs", "Short", "Medium", "Long"]
SPHERE_W64 = ("g80b_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_rollfix", "width 64 with the latent sphere")
SIX_SIX_WORDS = [("w320 ", "width 320, "), ("w64 ", "width 64, "), ("w384 2+4 ", "pink: width 384, 2 + 4, "),
                 (" grey 32", " with grey's 32 distances"), (" cd125", ": cooldown from 125k"),
                 (" cd100", ": cooldown from 100k"), (" seed", ", seed")]


def rows_of(name):
    with open(RESULTS / name) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def table(title, header, rows):
    """A Markdown table under a level-3 heading."""
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def score(value):
    return "" if value is None else f"{float(value):.4f}"


def steps(value):
    return f"{value:g}"


def six_six_label(label):
    """'w320 green cd125 seed 1' gives 'width 320, green: cooldown from 125k, seed 1'."""
    for short, long in SIX_SIX_WORDS:
        label = label.replace(short, long)
    return label


def horizon_table(title, name, label_column, step_column, rename=str):
    """A run, its stop and its 4 scores for each row of a TSV file with the columns gm, short, medium and long."""
    rows = [[rename(r[label_column]), r[step_column]] + [score(r[h]) for h in HORIZONS] for r in rows_of(name)]
    return table(title, ["Run", "Stop (k)"] + HORIZON_HEADER, rows)


def green_rows():
    """The points of the forecast and reconstruction figure: one row for each run and data seen."""
    starred = green.normalised_points()
    panels = [green.panel_points(tables, forecast) for _, _, tables, forecast in green.PANELS]
    rows = []
    for arm, label, *_ in green.RUNS:
        for seen in sorted(set().union(*(panel.get(arm, {}) for panel in panels))):
            forecast, transformer, linear = (panel.get(arm, {}).get(seen) for panel in panels)
            rollout = "" if forecast is None or arm == green.MPE else (
                "normalised" if seen in starred.get(arm, set()) else "raw")
            rows.append([green.run_code(label), steps(seen / green.XSCALE.get(arm, 1)), steps(seen),
                         score(forecast), rollout, score(transformer), score(linear)])
    return rows


def sphere_w64_rows():
    """The width-64 run with the latent sphere: only the latent sphere figure has it (batch 256)."""
    run, label = SPHERE_W64
    points = sorted((float(k), v) for r, k, v in (line.split() for line in open(RESULTS / "grid40k_gm_points.tsv"))
                    if r == run)
    return [[label, steps(k), steps(4 * k), score(v), "normalised", "", ""] for k, v in points]


def rollout_rows():
    """The stops with the scores of the raw and of the normalised rollout, in the order of the runs of the figure."""
    order = [arm for arm, *_ in green.RUNS]
    codes = {arm: green.run_code(label) for arm, label, *_ in green.RUNS}
    rows = sorted(rows_of("best_stop_rescores.tsv"), key=lambda r: (order.index(r["run"]), int(r["stop_k"])))
    return [[codes[r["run"]], r["stop_k"], score(r["gm_rel_mase"]), score(r["official"])] for r in rows]


def main():
    print("\n\n".join([
        horizon_table("The 6 + 6 runs, pink and MPE", "scores_6p6.tsv", "label", "stop_k", six_six_label),
        horizon_table("MPE and MPE 2x", "mpe2x_scores.tsv", "label", "stop_k"),
        horizon_table("Pink and the teacher EMA 2 times slower", "pink_ema_scores.tsv", "label", "stop_k"),
        horizon_table("Green at width 384 with three schedules", "schedule_cosine_vs_cooldown_points.tsv",
                      "schedule", "step_k"),
        table("The runs of the forecast and reconstruction figure and of the latent sphere figure",
              ["Run", "Step (k)", "Data seen (k batch-64 steps)", "Forecast (B4)", "Rollout of the forecast eval",
               "R, transformer head", "R, linear head"], green_rows() + sphere_w64_rows()),
        horizon_table("DGY, MPE and Moirai small 1.1-R by horizon", "horizon_scores.tsv", "label", "stop_k"),
        table("The forecast scores of the raw and of the normalised rollout",
              ["Run", "Stop (k)", "Normalised rollout", "Raw rollout"], rollout_rows()),
    ]))


if __name__ == "__main__":
    main()
