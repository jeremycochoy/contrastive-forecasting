"""cf#513: the progress of each ablation run (a table) and its score curves against its reference (framed blocks:
GM-MASE and GM-CRPS at the context 32,768, all horizons). Run it again to update:
    python3 plot_ablation_curves.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

from plot_scores_by_horizon import BOXRES, C1_RUN, REF_C, REF_L, ours_points

OUT = Path(__file__).parent
CLAIMS = BOXRES / "ablation_claims"
STOPS = (10, 20, 40, 80)
DECODES = ("ts", "ts_c8192", "ts_c1024")
# The panel titles take the words of the "Replaced by" column of the report tables.
L_RUNS = [("0", "[E+Lrep] seed 2", REF_L + "_ab00_seed2"),
          ("1", "No forked ARMA series", REF_L + "_ab01_noarma"),
          ("2", "No crossfade series", REF_L + "_ab02_nocrossfade"),
          ("3", "No mixup", REF_L + "_ab03_nomixup"),
          ("4", "EWMA normalisation", REF_L + "_ab04_ewma"),
          ("6", "GRU patch embedding", REF_L + "_ab06_gru"),
          ("7", "No sphere ([C+Lrep])", "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"),
          ("8", "No convolution", REF_L + "_ab08_noconv"),
          ("9", "DropKey, p = 0.1", REF_L + "_ab09_dropkey01"),
          ("10", "Dropout, p = 0.1, in the blocks", REF_L + "_ab10_dropout01"),
          ("11", "Student targets", REF_L + "_ab11_noema"),
          ("12", "No SIGReg on e", REF_L + "_ab12_nosigrege"),
          ("13", "No SIGReg on h", REF_L + "_ab13_nosigregh"),
          ("14", "No L_rep ([E])", "timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"),
          ("16", "Student targets and no L_rep", REF_L + "_ab16_noema_norep"),
          ("17", "No SIGReg at all", REF_L + "_ab17_nosigreg"),
          ("18", "Constant momentum 0.99995", REF_L + "_ab18_emaconst")]
C_RUNS = [("C1", "No representation positive", C1_RUN),
          ("C3", "Matched negatives, no representation positive",
           "timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"),
          ("C4", "No sphere", REF_C + "_abC4_nosphere"), ("C5", "Student targets", REF_C + "_abC5_noema"),
          ("C6", "No SIGReg at all", REF_C + "_abC6_nosigreg"), ("C7", "Constant momentum 0.99995", REF_C + "_abC7_emaconst")]


def step_of(run):
    """The last step of the newest losses file of the run on elisa, or None."""
    files = sorted((BOXRES / run / "checkpoints").glob("*losses.csv"), key=lambda f: f.stat().st_mtime)
    if not files:
        return None
    last = files[-1].read_text().strip().splitlines()[-1].split(",")[0]
    return int(float(last)) if last.replace(".", "").isdigit() else None


def scored(run, k):
    """The count of the contexts with a score file at the stop k (0 to 3)."""
    names = [f.name for f in (BOXRES / run / "results_box").glob(f"score_{run}_*{k}k_*.txt")]
    pattern = re.compile(rf"^score_{re.escape(run)}_(r\d+_)?{k}k_(ts|ts_c8192|ts_c1024)_[0-9a-f]+\.txt$")
    return len({pattern.match(n).group(2) for n in names if pattern.match(n)})


def cell(run, k):
    n = scored(run, k)
    if n == 3:
        return "done"
    if (CLAIMS / f"{run}_{k}k").exists():
        return f"head runs ({n}/3 scores)" if n else "head runs"
    return f"{n}/3 scores" if n else "open"


def table(rows, title):
    lines = [f"**{title}**", "", "| # | Run | Trainer step | " + " | ".join(f"{k}k" for k in STOPS) + " |",
             "|---|---|---|" + "---|" * len(STOPS)]
    for num, name, run in rows:
        step = step_of(run)
        state = "not started" if step is None else ("80k" if step >= 80000 else f"{step / 1000:.1f}k")
        lines.append(f"| {num} | {name} | {state} | " + " | ".join(cell(run, k) for k in STOPS) + " |")
    return "\n".join(lines)


ROW_HUE, REF_HUE, INK, GRID = "#257de0", "#8c8c8c", "#191919", "#e6e6e6"   # the hues of the paper figures


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def points(run, metric):
    return dict(ours_points(run, "ts", "all", metric)) if run else {}


def limits(rows, refs, metric):
    """The shared y range of the paper figure: the reference seeds and every ablation value near them. A value
    far above (the runs with no EMA teacher) sits at the top edge with its number."""
    ref_values = [v for run in refs for v in points(run, metric).values()]
    low, high = min(ref_values), max(ref_values)
    near = [v for _, _, run in rows for v in points(run, metric).values() if v < high + 2 * (high - low)]
    low, high = min(ref_values + near), max(ref_values + near)
    pad = 0.08 * (high - low or 0.05)
    return low - pad, high + pad


SEED_STYLES = (("seed 1", "-", 2.0, None), ("seed 2", "--", 1.6, "white"), ("seed 3", ":", 1.6, "white"))


def panel(ax, run, refs, metric, top):
    """One ablation: the reference seeds, their range, and the ablation (the paper figure, plot_ablations.py)."""
    seeds = [points(r, metric) for r in refs]
    got = points(run, metric)
    for r, pts, (label, ls, lw, mfc) in zip(refs, seeds, SEED_STYLES):
        if pts and run != r:
            ax.plot(*zip(*sorted(pts.items())), color=REF_HUE, lw=lw, ls=ls, marker="o", ms=5,
                    mfc=mfc or REF_HUE, label=f"reference, {label}")
    ks = [k for k in sorted(seeds[0]) if all(k in p for p in seeds[1:])]
    if len(ks) > 1:
        ax.fill_between(ks, [min(p[k] for p in seeds) for k in ks], [max(p[k] for p in seeds) for k in ks],
                        color=REF_HUE, alpha=0.25, lw=0, zorder=0, label=f"range of the {len(seeds)} seeds")
    if got:
        ks = sorted(got)
        ax.plot(ks, [min(got[k], top) for k in ks], color=ROW_HUE, lw=2, marker="o", ms=6, label="ablation")
        for k in ks:
            if got[k] > top:
                ax.plot(k, top, marker="^", ms=9, color=ROW_HUE, clip_on=False)
                ax.annotate(f"{got[k]:.2f}", (k, top), textcoords="offset points", xytext=(4, -10), fontsize=8,
                            color=INK)


def draw(rows, refs, metric, name, title):
    """One panel for each ablation run, shared axes, the steps on a log scale (as the figures of the paper)."""
    low, high = limits(rows, refs, metric)
    ncols = 4
    nrows = -(-len(rows) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows + 0.8), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    for ax, (num, label, run) in zip(axes.flat, rows):
        panel(ax, run, refs, metric, high)
        ax.set_title(label, color=INK, fontsize=10)
        ax.set_ylim(low, high)
        style(ax)
    for col in range(ncols):
        last = max(r for r in range(nrows) if r * ncols + col < len(rows))
        axes[last, col].xaxis.set_tick_params(labelbottom=True)
        axes[last, col].set_xlabel("steps (thousands, log scale)", color=INK)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xticks(STOPS, [str(k) for k in STOPS])
    axes[0, 0].minorticks_off()
    for ax in axes[:, 0]:
        ax.set_ylabel(f"GM-{metric.upper()}", color=INK)
    handles, names = {}, {}
    for ax in axes.flat:
        for h, n in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(n, h)
    fig.legend(list(handles.values()), list(handles), loc="lower center", frameon=False, ncol=5)
    fig.suptitle(title, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = OUT / name
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)


def main():
    print(table(L_RUNS, "L_align ablation (reference [E+Lrep])"))
    print()
    print(table(C_RUNS, "Contrastive ablation (reference: the contrastive loss with the sphere)"))
    refs_l = [REF_L, REF_L + "_ab00_seed2"]
    refs_c = [REF_C, REF_C + "_abC0_seed2", REF_C + "_abC0_seed3"]
    for metric in ("mase", "crps"):
        note = f"GM-{metric.upper()} against the steps · context 32,768, all horizons, D2Z 15k heads · lower is better"
        draw(L_RUNS, refs_l, metric, f"curves_ablation_lalign_{metric}.png",
             f"L_align ablation: {note}\nreference: [E+Lrep], seeds 1 and 2")
        draw(C_RUNS, refs_c, metric, f"curves_ablation_contrastive_{metric}.png",
             f"contrastive ablation: {note}\nreference: the contrastive loss with the sphere, seeds 1, 2 and 3")

if __name__ == "__main__":
    main()
