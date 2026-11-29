"""The figures of the paper ablations (#482): the GM-MASE of each row against
the reference, from the score files of the follower.

A score file holds one number: the GM-Relative MASE over the 97 GIFT-Eval
configurations of one stop of one run, with the control head of 30k steps
(``score_<run>_bb<k>k_h30k_control.txt``, 4 decimals). The tables and figures
use the unrounded value of the 97 result rows (gm_crps.py) where they exist,
and the score file else. The reference scores are those of
#425 (hp64/ff, read only). The ablation scores are in cf-482/ff, with the
scores of a second training of the reference (REF2: the same recipe with
another seed), which gives the noise of one training.

Outputs (default: the results/ and plots/ folders of the report):
  results/ablation_gm_mase.csv     one line per row and stop, with the reference
  plots/ablation_gm_mase_166k.png  the GM-MASE of each row at 166k
  plots/ablation_gm_mase_steps.png the GM-MASE of each row against the steps
With --metric crps: the same files with gm_crps in place of gm_mase, from the
GM-Relative CRPS of results/gm_crps.csv (scripts/gm_crps.py).

Usage: python3 plot_ablations.py [--ref-ff <folder>] [--ablation-ff <folder>] [--out <report folder>]
"""
import argparse
import csv
import functools
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
STOPS = [10, 25, 50, 75, 100, 125, 150, 166]
FINAL = 166
REF_FF = "/home/jupyter/cf_runs/hp64/ff"
ABLATION_FF = "/home/jupyter/cf_runs/cf-482/ff"
# The second training of the reference: --seed 20260521 (the reference: 20260520).
REF2 = "g166b_w320e6f6_ab00_ref_seed2"
# The short label of each row, for the axes.
LABELS = {1: "No synthetic series", 2: "No crossfade series", 3: "No mixup",
          4: "Instance normalization", 5: "No time-scale embedding", 6: "TimesFM patch embedding",
          7: "No sphere", 8: "No convolution", 9: "No DropKey", 10: "No dropout",
          11: "No EMA teacher", 12: "No SIGReg on $e$", 13: "No SIGReg on $h$",
          14: r"No $\mathcal{L}_{\mathrm{rep}}$",
          15: r"$\mathcal{L}_{\mathrm{align}}$ at distance 1",
          16: r"No EMA teacher, no $\mathcal{L}_{\mathrm{rep}}$",
          17: "No SIGReg"}
ROW_HUE, REF_HUE, INK, GRID = "#257de0", "#8c8c8c", "#191919", "#e6e6e6"


def load_rows():
    """The ROWS table of make_runs.py: (row, short, part, ours, replaced, edits)."""
    spec = importlib.util.spec_from_file_location("make_runs", HERE / "make_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=None)
def gm_crps_module():
    spec = importlib.util.spec_from_file_location("gm_crps_482", HERE / "gm_crps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(ff, run, k):
    """The GM-MASE of a run at a stop: unrounded from its 97 result rows, else from its score
    file, or None when both are missing."""
    raw = gm_crps_module().raw_gm_mase(str(ff), run, k)
    if raw is not None:
        return raw
    path = Path(ff) / "results" / f"score_{run}_bb{k}k_h30k_control.txt"
    return float(path.read_text().split()[0]) if path.is_file() else None


def table(ref_ff, ablation_ff):
    """One dict per row and stop: the row, its labels, the stop, its GM-MASE
    (None when not scored yet), the GM-MASE of the reference and of its
    second training."""
    runs = load_rows()
    out = []
    for row, short, part, ours, replaced, _ in runs.ROWS:
        name = runs.run_name(row, short)
        for k in STOPS:
            out.append(dict(row=row, run=name, part=part, ours=ours,
                            replaced=replaced, stop_k=k,
                            gm_mase=score(ablation_ff, name, k),
                            reference=score(ref_ff, runs.REF, k),
                            reference_seed2=score(ablation_ff, REF2, k)))
    return out


def crps_table(path):
    """The lines of table() with the GM-Relative CRPS of results/gm_crps.csv
    (scripts/gm_crps.py) in gm_crps, reference and reference_seed2."""
    runs = load_rows()
    with open(path) as f:
        crps = {(r["run"], int(r["stop_k"])): float(r["gm_crps"]) for r in csv.DictReader(f)}
    out = []
    for row, short, part, ours, replaced, _ in runs.ROWS:
        name = runs.run_name(row, short)
        for k in STOPS:
            out.append(dict(row=row, run=name, part=part, ours=ours, replaced=replaced,
                            stop_k=k, gm_crps=crps.get((name, k)),
                            reference=crps.get((runs.REF, k)),
                            reference_seed2=crps.get((REF2, k))))
    return out


def write_csv(lines, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        for line in lines:
            writer.writerow({k: "" if v is None else round(v, 6) if isinstance(v, float) else v
                             for k, v in line.items()})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)


def positions(rows):
    """The x of each row: one gap between two parts of the table."""
    xs, x, last = {}, 0.0, None
    for line in rows:
        if last is not None and line["part"] != last:
            x += 0.8
        xs[line["row"]], x, last = x, x + 1.0, line["part"]
    return xs


def plot_final(lines, out, key="gm_mase", name="GM-MASE"):
    """The metric ``key`` of each row at 166k, with a stem from the mean of the two references."""
    final = [line for line in lines if line["stop_k"] == FINAL]
    ref, ref2 = final[0]["reference"], final[0]["reference_seed2"]
    xs = positions(final)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    left, right = min(xs.values()) - 0.6, max(xs.values()) + 0.5  # the lines end before their labels
    refs = [(value, seed, dash) for value, seed, dash in ((ref, 1, "--"), (ref2, 2, ":")) if value is not None]
    base = sum(value for value, _, _ in refs) / len(refs) if refs else None
    if len(refs) == 2:
        ax.fill_between([left, right], min(ref, ref2), max(ref, ref2), color=REF_HUE, alpha=0.25, lw=0, zorder=0)
    for value, _, dash in refs:
        ax.hlines(value, left, right, color=REF_HUE, ls=dash, lw=1.5, zorder=1)
    if refs:
        labels = [f"reference, seed {seed}: {value:.4f}" for value, seed, _ in sorted(refs, reverse=True)]
        ax.text(right + 0.2, base, "\n".join(labels), color=INK, fontsize=9, ha="left", va="center")
    for line in final:
        x, value = xs[line["row"]], line[key]
        if value is None:
            ax.text(x, base if base is not None else 1.0, "not\nscored\n", color=REF_HUE,
                    fontsize=7, ha="center", va="bottom")
            continue
        if base is not None:
            ax.plot([x, x], [base, value], color=ROW_HUE, lw=2, zorder=2)
        ax.plot(x, value, "o", color=ROW_HUE, ms=8, mec="white", mew=2, zorder=3)
    for part in dict.fromkeys(line["part"] for line in final):
        span = [xs[line["row"]] for line in final if line["part"] == part]
        ax.text(sum(span) / len(span), 1.02, part, transform=ax.get_xaxis_transform(),
                ha="center", color=INK, fontsize=10, fontweight="bold")
    ax.set_xticks([xs[line["row"]] for line in final])
    ax.set_xticklabels([LABELS[line["row"]] for line in final], rotation=35, ha="right")
    ax.set_ylabel(f"{name} at 166k (lower is better)", color=INK)
    ax.set_xlim(min(xs.values()) - 0.6, max(xs.values()) + 4.9)  # room for the labels of the references
    style(ax)
    fig.suptitle("Each ablation at 166k steps against the reference", color=INK, y=0.99)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def band(ax, ref, ref2):
    """The range of the two references: the area between the two reference
    trainings ({stop: GM-MASE} each), at the stops where both have a score."""
    ks = [k for k in STOPS if k in ref and k in ref2]
    if len(ks) > 1:
        ax.fill_between(ks, [min(ref[k], ref2[k]) for k in ks],
                        [max(ref[k], ref2[k]) for k in ks], color=REF_HUE,
                        alpha=0.25, lw=0, zorder=0, label="range of the 2 seeds")


def plot_steps(lines, out, key="gm_mase", name="GM-MASE"):
    """The GM-MASE of each row against the steps, one panel per row, with the
    reference curve in each panel."""
    rows = list(dict.fromkeys(line["row"] for line in lines))
    values = [v for line in lines
              for v in (line[key], line["reference"], line["reference_seed2"])
              if v is not None]
    low, high = (min(values), max(values)) if values else (0.9, 1.0)
    pad = 0.08 * (high - low or 0.05)
    ncols = 4
    nrows = -(-len(rows) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    for ax, row in zip(axes.flat, rows):
        mine = [line for line in lines if line["row"] == row]
        ref = [(line["stop_k"], line["reference"]) for line in mine
               if line["reference"] is not None]
        ref2 = [(line["stop_k"], line["reference_seed2"]) for line in mine
                if line["reference_seed2"] is not None]
        got = [(line["stop_k"], line[key]) for line in mine
               if line[key] is not None]
        if ref:
            ax.plot(*zip(*ref), color=REF_HUE, lw=2, marker="o", ms=5,
                    label="reference, seed 1")
        if ref2:
            ax.plot(*zip(*ref2), color=REF_HUE, lw=1.6, ls="--", marker="o", ms=5,
                    mfc="white", label="reference, seed 2")
        band(ax, dict(ref), dict(ref2))
        if got:
            ax.plot(*zip(*got), color=ROW_HUE, lw=2, marker="o", ms=6,
                    mec=ROW_HUE, label="ablation")
        ax.set_title(LABELS[row], color=INK, fontsize=10)
        ax.set_ylim(low - pad, high + pad)
        style(ax)
    # The step labels go under the lowest panel of each column.
    for col in range(ncols):
        last = max(r for r in range(nrows) if r * ncols + col < len(rows))
        axes[last, col].xaxis.set_tick_params(labelbottom=True)
        axes[last, col].set_xlabel("steps (thousands, log scale)", color=INK)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xticks([10, 25, 50, 100, 166], ["10", "25", "50", "100", "166"])
    axes[0, 0].minorticks_off()
    for ax in axes[:, 0]:
        ax.set_ylabel(name, color=INK)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", frameon=False, ncol=2)
    fig.suptitle(f"{name} of each ablation against the steps, with the reference",
                 color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref-ff", default=REF_FF)
    p.add_argument("--ablation-ff", default=ABLATION_FF)
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--metric", choices=("mase", "crps"), default="mase")
    p.add_argument("--crps-table", type=Path, default=HERE.parent / "results" / "gm_crps.csv")
    a = p.parse_args(argv)
    key, name = ("gm_crps", "GM-CRPS") if a.metric == "crps" else ("gm_mase", "GM-MASE")
    lines = (crps_table(a.crps_table) if a.metric == "crps"
             else table(a.ref_ff, a.ablation_ff))
    write_csv(lines, a.out / "results" / f"ablation_{key}.csv")
    (a.out / "plots").mkdir(parents=True, exist_ok=True)
    plot_final(lines, a.out / "plots" / f"ablation_{key}_166k.png", key, name)
    plot_steps(lines, a.out / "plots" / f"ablation_{key}_steps.png", key, name)
    scored = sum(line[key] is not None for line in lines)
    print(f"{scored} of {len(lines)} row stops scored; wrote {a.out}/results and {a.out}/plots")


if __name__ == "__main__":
    main()
