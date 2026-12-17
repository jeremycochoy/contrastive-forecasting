"""GM-MASE and GM-CRPS of the 3 patch-32 runs and the patch-16 run against the Timestral run of the same window,
and their table.

    python3 plot_scores_p32.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_p32.png and prints the table `patch32_runs` of details.json.

The 4 runs train from scratch at width 192 with 8 heads of 24, the EMA ramp 0.99995 to 1, D2Z over 80,000
steps and the rows of the Timestral run of the same window (code c74fa6a4: the rules of Timestral for the
values that are not observed, --late-queries off). The 3 patch-32 runs have --patch 32. The patch-16 run is
the 8 + 8 run with --patch 16. Each score: B4 with the Timestral decode (score.py of 8090b8a0,
--decode timestral), from results/<run>/scores.csv.

The figure: all 97 configurations at the context of 8,192 values, the only context of the Timestral scores
(results/timestral_moirai_cov8h_d2z*_terms.csv). The decode labels: ts_c8192 for the 2 runs at window 32,768,
ts for the 2 runs at window 8,192. Left column: window 32,768, against moirai_cov8h_d2z_32k. Right column:
window 8,192, against moirai_cov8h_d2z, with the EMA-ramp run with L_rep 1 of plots/scores_stage2_w8192.png
(patch 16, 6 + 6 layers, B4 with our decode) as a pale line. Each panel has a band of one noise threshold
around the Timestral line. Open markers at 10k: the 10k head of the same run with our decode (--decode ours, folder
eval/10k/ours_c8192_8090b8a0, the last lines of score.log). The x axis stops at the last scored stop.
"""
import re
from collections import namedtuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402

import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
RES = EXP / "results"
OUT = EXP / "plots" / "scores_p32.png"
Run = namedtuple("Run", "run name decode hue marker")
# The hues: slots 2, 7, 1 and 8 of the palette of the dataviz skill (validate_palette.js: PASS on the hard checks).
# Slot 8 and the pale olive line: a CVD WARN (deutan 6.9), thus the patch-16 run also has its own marker.
W32 = [Run("timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k",
           "L_align, no L_rep · patch 32 · 6 + 6 layers", "ts_c8192", "#f47230", "P"),
       Run("timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k",
           "L_align, L_rep 1, positive pair removed · patch 32 · 6 + 6 layers", "ts_c8192", "#6a4ce2", "h")]
W8 = [Run("timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k",
          "L_align, L_rep 1, positive pair removed · patch 32 · 8 + 8 layers", "ts", "#257de0", "o"),
      Run("timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k",
          "L_align, L_rep 1, positive pair removed · patch 16 · 8 + 8 layers", "ts", "#ec4647", "s")]
# The EMA-ramp run of the same loss at patch 16 and window 8,192 (B4 with our decode): the base of each run.
BASES = {"timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
         "timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
         "timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
         "timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"}
BASE = Run("timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
           "pale: EMA ramp 0.99995 to 1 · L_align, L_rep 1, positive pair removed\n"
           "patch 16 · 6 + 6 layers · B4 score, our decode (the olive line of the second figure)",
           "b4", "#8a7a00", "h")
TS32 = ("timestral_moirai_cov8h_d2z_32k_terms", "Timestral moirai_cov8h_d2z_32k (value space)", "^")
TS8 = ("timestral_moirai_cov8h_d2z_terms", "Timestral moirai_cov8h_d2z (value space) · 8 layers", "D")
COLUMNS = [  # (title, our runs, the Timestral run, the legend title)
    ("window 32,768 · batch 64", W32, TS32,
     "Window 32,768 · batch 64 · rows 53 real (covariates) / 2 ARMA / 4 composite / 5 crossfade"),
    ("window 8,192 · batch 256", W8, TS8,
     "Window 8,192 · batch 256 · rows 212 real (covariates) / 8 ARMA / 16 composite / 20 crossfade"),
]
SHARED = ("Our runs: width 192, 8 heads of 24 · from scratch · EMA ramp 0.99995 to 1 · "
          "rate: 10k warmup to 1e-3, then linear to 0 at 80k (D2Z)\n"
          "the rules of Timestral for the values that are not observed · head trained after the backbone (D2Z 15k) · "
          "B4 score, Timestral decode (mirror average, clamp at 0, quantile cap, full context per pass)")
BAND = "Timestral run ± noise threshold: the largest score gap between 2 seeds of our width-320 backbone"
OPEN = "open marker: the 10k head of the same run, B4 score with our decode (the decode of the earlier scores)"
NOISE = SC.NOISE
PALE_ALPHA = 0.35


def ours(run, decode):
    """{stop_k: (GM-MASE, GM-CRPS)} of one decode label of one of our runs."""
    s = pd.read_csv(RES / run / "scores.csv", dtype={"score_sha": str})
    s = s[s.decode == decode]
    return {int(k): (m, c) for k, m, c in zip(s.stop_k, s.gm_mase, s.gm_crps)}


def timestral(stem):
    """{stop_k: (GM-MASE, GM-CRPS)} of a Timestral run, all 97 configurations, context 8,192."""
    s = pd.read_csv(RES / f"{stem}.csv")
    s = s[s.term == "all"]
    return {int(k): (m, c) for k, m, c in zip(s.stop_k, s.gm_mase, s.gm_crps)}


def our_decode(run):
    """(GM-MASE, GM-CRPS) of the 10k head with --decode ours at the context 8,192, or None."""
    log = RES / run / "eval" / "10k" / "ours_c8192_8090b8a0" / "score.log"
    if not log.exists():
        return None
    text = log.read_text()
    return tuple(float(re.search(rf"^GM-{m} \(97 configs\): ([0-9.]+)", text, re.M).group(1)) for m in ("MASE", "CRPS"))


def last_stop():
    return max(k for col in COLUMNS for r in col[1] for k in ours(r.run, r.decode))


def panel(ax, m, runs, ts, last):
    SC.style(ax)
    stem, name, marker = ts
    t = {k: v for k, v in timestral(stem).items() if k <= last}
    x = sorted(t)
    y = [t[k][m] for k in x]
    ax.fill_between(x, [v - NOISE[("mase", "crps")[m]] for v in y], [v + NOISE[("mase", "crps")[m]] for v in y],
                    color=SC.INK, alpha=0.10, linewidth=0, label=BAND, zorder=0)
    ax.plot(x, y, color=SC.INK, marker=marker, markersize=7, linewidth=1.4, linestyle=(0, (4, 2)), label=name,
            zorder=2)
    handles = []
    if runs is W8:
        b = {k: v for k, v in ours(BASE.run, BASE.decode).items() if k <= last}
        ax.plot(sorted(b), [b[k][m] for k in sorted(b)], color=BASE.hue, marker=BASE.marker, markersize=7,
                linewidth=1.6, alpha=PALE_ALPHA, label=BASE.name, zorder=2.5)
    for i, r in enumerate(runs):  # the first run on top: at 10k, the 2 runs at window 32,768 overlap
        s = ours(r.run, r.decode)
        ax.plot(sorted(s), [s[k][m] for k in sorted(s)], color=r.hue, marker=r.marker, markersize=8.5,
                linewidth=2.2, label=r.name, zorder=3.1 - 0.05 * i)
        test = our_decode(r.run)
        if test:
            ax.plot([10, 10], [s[10][m], test[m]], color=r.hue, linewidth=0.9, zorder=2.8)
            handles.append(ax.plot([10], [test[m]], color=r.hue, marker=r.marker, markersize=8.5,
                                   markerfacecolor="white", markeredgewidth=1.5, linestyle="none", zorder=3.2)[0])
    stops = sorted({k for r in runs for k in ours(r.run, r.decode)} | set(x))
    ax.set_xticks(stops, [f"{k}k" for k in stops], fontsize=8.5)
    ax.set_xlim(stops[0] - 4, stops[-1] + 4)
    return handles


def table():
    """The markdown of the table `patch32_runs` of details.json."""
    runs = W32 + W8
    ts32, ts8 = timestral(TS32[0]), timestral(TS8[0])
    pair = lambda v: f"{v[0]:.4f} / {v[1]:.4f}" if v else "n/a"
    diff = lambda a, b: (f"{a[0] - b[0]:+.4f} / {a[1] - b[1]:+.4f}".replace("-", "\u2212")) if a and b else "n/a"
    full = {r.run: ("ts", "32,768" if r in W32 else "8,192") for r in runs}
    rows = ["| Stop | Context | No L_rep, window 32,768 | L_rep 1, window 32,768 | 8 + 8 layers, patch 32, window 8,192 "
            "| 8 + 8 layers, patch 16, window 8,192 | moirai_cov8h_d2z_32k | moirai_cov8h_d2z |",
            "|---|---|---|---|---|---|---|---|"]
    stops = sorted({k for r in runs for k in ours(r.run, "ts")})
    for k in stops:
        for context, labels in (("32,768", {"ts"}), ("8,192", {"ts_c8192", "ts"}), ("1,024", {"ts_c1024"})):
            cells = []
            for r in runs:
                got = [d for d in labels if (d != "ts" or full[r.run][1] == context) and k in ours(r.run, d)]
                cells.append(pair(ours(r.run, got[0])[k]) if got else "n/a")
            if set(cells) == {"n/a"}:
                continue
            t32, t8 = (ts32.get(k), ts8.get(k)) if context == "8,192" else (None, None)
            rows.append(f"| {k}k | {context} | " + " | ".join(cells) + f" | {pair(t32)} | {pair(t8)} |")
    rows += ["", "Each run minus the Timestral run of its window at the same step, context 8,192:", "",
             "| Stop | No L_rep, window 32,768, minus moirai_cov8h_d2z_32k "
             "| L_rep 1, window 32,768, minus moirai_cov8h_d2z_32k "
             "| 8 + 8 layers, patch 32, window 8,192, minus moirai_cov8h_d2z "
             "| 8 + 8 layers, patch 16, window 8,192, minus moirai_cov8h_d2z |",
             "|---|---|---|---|---|"]
    for k in stops:
        cells = [diff(ours(r.run, r.decode).get(k), (ts32 if r in W32 else ts8).get(k)) for r in runs]
        rows.append(f"| {k}k | " + " | ".join(cells) + " |")
    rows += ["", "The 10k heads with our decode (`--decode ours`), context 8,192. The last column: minus the EMA-ramp "
             "run of the same loss at patch 16 and window 8,192 (6 + 6 layers, our decode, 10k):", "",
             "| Run | Our decode | Timestral decode | Our decode minus Timestral decode "
             "| Our decode minus the EMA-ramp run of the same loss |", "|---|---|---|---|---|"]
    for r in runs:
        test = our_decode(r.run)
        if test:
            ts10, base10 = ours(r.run, r.decode)[10], ours(BASES[r.run], "b4")[10]
            rows.append(f"| {', '.join(r.name.split(' · '))}, "
                        f"{'window 32,768' if r in W32 else 'window 8,192'} | {pair(test)} | {pair(ts10)} | "
                        f"{diff(test, ts10)} | {diff(test, base10)} |")
    return "\n".join(rows)


def main():
    last = last_stop()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6))
    fig.suptitle("Patch 32 and patch 16 against the Timestral run of the same window, context 8,192, "
                 "all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    opens = {}
    for c, (title, runs, ts, _) in enumerate(COLUMNS):
        for m, (metric, label) in enumerate(SC.METRICS):
            ax = axes[m, c]
            opens.setdefault(c, panel(ax, m, runs, ts, last))
            ax.set_title(f"{label}, {title}", color=SC.INK, fontsize=10.5, loc="left")
            ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if m == 1:
                ax.set_xlabel("Step of the D2Z run", color=SC.INK2, fontsize=9)
    top = 0.30  # the panels end above this height (figure fraction)
    fig.tight_layout(rect=(0, top, 1, 0.97))
    fig.text(0.01, top - 0.005, SHARED, ha="left", va="top", color=SC.INK, fontsize=8.6)
    style = dict(loc="upper left", frameon=False, fontsize=8.4, labelcolor=SC.INK, title_fontsize=8.6,
                 alignment="left", handler_map={tuple: HandlerTuple(ndivide=None)})
    for c, (_, runs, ts, legend_title) in enumerate(COLUMNS):
        handles, labels = axes[0, c].get_legend_handles_labels()
        handle = dict(zip(labels, handles))
        names = [r.name for r in runs] + [ts[1], BAND] + ([BASE.name] if runs is W8 else [])
        items = [handle[n] for n in names]
        if opens[c]:
            items.append(tuple(opens[c]))
            names.append(OPEN)
        leg = fig.legend(items, names, bbox_to_anchor=(0.01 + 0.5 * c, top - 0.055), title=legend_title, **style)
        leg.get_title().set_color(SC.INK)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)
    print(table())


if __name__ == "__main__":
    main()
