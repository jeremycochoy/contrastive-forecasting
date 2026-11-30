"""The loss composition of dark green trained on the data of the Timestral composite run
(#489), beside the two dark green trainings: the weighted parts of the training loss over
the steps.

The trainer logs ``loss`` as the sum of these parts, with the flags of dark green
(--align-loss-weight 10, --train-rollout-depth 3 --train-rollout-reduce sum, SIGReg
weights 1, CPC and align-MoCo weights 0):

  align_dist1      10 x l_align: L_align at distance 1 (rollout depth 0)
  align_dist2to4   L_align at distances 2 to 4 (depths 1 to 3), each at the weight 10.
                   It has no column: loss minus the other parts.
  sigreg_e         1 x sigreg_e: SIGReg on e
  sigreg_h         1 x sigreg_h: SIGReg on h
  rep              rep_w x l_rep: L_rep at the weight of the step (0.1)

Each value is the mean over BINS log-spaced bins of steps from 1k to 166k. All the panels
have one y range: the range of the parts and the total after the warmup (10k), with a
margin. A panel with a higher total in the warmup gives its peak. The cooldown of the run
gets a panel only when its losses CSV reaches 166k steps (round 2).

Inputs (read only): the losses CSVs (``<run>_losses.csv``, ``<run>_r<k>_losses.csv``) in
the ckpt folder of each run. A resume writes a new leg, and a later leg replaces the rows
of the earlier legs from its first step (src/loss_parts.py).

Outputs: results/loss_parts_binned.tsv and plots/loss_composition.png.
Usage: python3 loss_composition.py [--run-ckpt <folder>] [--cooldown-ckpt <folder>]
           [--seed1-ckpt <folder>] [--seed2-ckpt <folder>] [--out <report folder>]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from src.loss_parts import log_binned_means, read_loss_legs  # noqa: E402

RUN = "g166b_w320e6f6_timestral_mix"
COOLDOWN = RUN + "_cd125to1em6"
SEED1 = "g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k"
SEED2 = "g166b_w320e6f6_ab00_ref_seed2"
RUN_CKPT = Path("/home/jupyter/cf_runs/cf-489") / RUN / "ckpt"
COOLDOWN_CKPT = Path("/home/jupyter/cf_runs/cf-489") / COOLDOWN / "ckpt"
SEED1_CKPT = Path("/home/jupyter/cf_runs/hp64") / SEED1 / "ckpt"
SEED2_CKPT = Path("/home/jupyter/cf_runs/cf-482") / SEED2 / "ckpt"
FIRST, LAST, BINS = 1000, 166_000, 60
WARMUP = 10_000  # the warmup of the learning rate: the stack range omits it
TICKS_K = [1, 10, 25, 50, 166]
INK = "#191919"
# part -> (column, weight): the weight is a number, or the column of the weight of the step.
LOGGED = {"align_dist1": ("l_align", 10.0), "sigreg_e": ("sigreg_e", 1.0),
          "sigreg_h": ("sigreg_h", 1.0), "rep": ("l_rep", "rep_w")}
REST = "align_dist2to4"  # no column: loss minus the logged parts
# part -> (hue, legend label), from the bottom of the stack up (the hues of #482).
PARTS = {
    "align_dist1": ("#257de0", r"$10\,\mathcal{L}_{\mathrm{align}}$, distance 1"),
    "align_dist2to4": ("#f2a600", r"$10\,\mathcal{L}_{\mathrm{align}}$, distances 2 to 4"),
    "sigreg_e": ("#008a17", "SIGReg on $e$"),
    "sigreg_h": ("#6a4ce2", "SIGReg on $h$"),
    "rep": ("#ee7fac", r"$0.1\,\mathcal{L}_{\mathrm{rep}}$"),
}


def first_row(path):
    """The first row of a losses CSV as a dict, or None for a CSV with no row."""
    with open(path) as f:
        return next(csv.DictReader(f), None)


def loss_legs(folder, run):
    """The losses CSVs of a run in the order of their first steps."""
    name = re.compile(rf"{re.escape(run)}(_r\d+)?_losses\.csv")
    firsts = {p: first_row(p) for p in Path(folder).glob("*_losses.csv")
              if name.fullmatch(p.name)}
    legs = sorted((p for p, row in firsts.items() if row),
                  key=lambda p: int(firsts[p]["step"]))
    if not legs:
        raise SystemExit(f"no losses CSV of {run} in {folder}")
    return legs


def read_parts(legs):
    """``(steps, {"total": loss, part: values})`` of each logged step of the legs."""
    names = ["loss"] + [column for column, _ in LOGGED.values()] + ["rep_w"]
    steps, values = read_loss_legs(legs, names)
    parts = {"total": values["loss"]}
    for part, (column, weight) in LOGGED.items():
        parts[part] = values[column] * (values[weight] if isinstance(weight, str) else weight)
    parts[REST] = values["loss"] - sum(v for k, v in parts.items() if k != "total")
    return steps, parts


def stack_layers(means):
    """``[(part, low, high)]``: the signed stack of the parts in the order of PARTS."""
    up = np.zeros(len(means["total"]))
    down, layers = up, []
    for part in (p for p in PARTS if p in means):
        value = np.nan_to_num(means[part])
        top, bottom = up + np.maximum(value, 0), down + np.minimum(value, 0)
        layers += [(part, up, top), (part, bottom, down)]
        up, down = top, bottom
    return [(p, low, high) for p, low, high in layers if np.any(high > low)]


def y_range(curves):
    """``(low, high)``: the parts and the totals of all runs after the warmup, with 5 %."""
    lows, highs = [0.0], [0.0]
    for centres, means in curves.values():
        late = centres > WARMUP
        layers = stack_layers(means)
        highs += [np.nanmax(means["total"][late], initial=0.0)]
        highs += [high[late].max(initial=0.0) for _, _, high in layers]
        lows += [low[late].min(initial=0.0) for _, low, _ in layers]
    return 1.05 * min(lows), 1.05 * max(highs)


def draw_stack(ax, centres, means, top):
    """The signed stack of the parts of one run and the total as a line."""
    for part, low, high in stack_layers(means):
        ax.fill_between(centres, low, high, color=PARTS[part][0], alpha=0.85, lw=0.4,
                        edgecolor="white", gid=part)
    ax.plot(centres, means["total"], color=INK, lw=1.2, gid="total")
    peak = int(np.nanargmax(means["total"])) if len(centres) else None
    if peak is not None and means["total"][peak] > top:
        ax.annotate(f"peak {means['total'][peak]:.1f}", (centres[peak], top), xytext=(5, -3),
                    textcoords="offset points", ha="left", va="top", fontsize=8, color=INK,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none",
                              alpha=0.9))


def style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#5f5f5f", labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def write_table(path, curves):
    """One line for each run and bin: the bin centre, the total and the parts."""
    names = ["total", *PARTS]
    with open(path, "w") as f:
        f.write("\t".join(["run", "bin_centre_step", *names]) + "\n")
        for run, (centres, means) in curves.items():
            for i, centre in enumerate(centres):
                cells = [f"{means[k][i]:.6f}" for k in names]
                f.write("\t".join([run, f"{centre:.0f}", *cells]) + "\n")


def panels(a):
    """``[(title, run, folder)]``. The cooldown joins only when its CSV reaches 166k."""
    out = [("Timestral data", RUN, a.run_ckpt),
           ("Dark green, seed 1", SEED1, a.seed1_ckpt),
           ("Dark green, seed 2", SEED2, a.seed2_ckpt)]
    try:
        legs = loss_legs(a.cooldown_ckpt, COOLDOWN)
    except SystemExit:
        return out
    with open(legs[-1]) as f:
        last = list(csv.DictReader(f))[-1]
    if int(last["step"]) >= LAST:
        out.insert(1, ("Timestral data, cooldown", COOLDOWN, a.cooldown_ckpt))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-ckpt", type=Path, default=RUN_CKPT)
    p.add_argument("--cooldown-ckpt", type=Path, default=COOLDOWN_CKPT)
    p.add_argument("--seed1-ckpt", type=Path, default=SEED1_CKPT)
    p.add_argument("--seed2-ckpt", type=Path, default=SEED2_CKPT)
    p.add_argument("--out", type=Path, default=HERE.parent)
    a = p.parse_args(argv)
    curves, titles = {}, {}
    for title, run, folder in panels(a):
        steps, parts = read_parts(loss_legs(folder, run))
        curves[run] = log_binned_means(steps, parts, FIRST, LAST, BINS)
        titles[run] = title
        print(f"{run}: last step {steps[-1]}")
    low, high = y_range(curves)
    count = len(curves)
    fig, axes = plt.subplots(1, count, figsize=(3.9 * count, 3.6), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    ax = axes.flat[0]
    ax.set_xscale("log")
    ax.set_xlim(FIRST, LAST)
    ax.set_xticks([k * 1000 for k in TICKS_K], [f"{k}k" for k in TICKS_K])
    ax.minorticks_off()
    ax.set_ylim(low, high)
    for panel, (run, (centres, means)) in zip(axes.flat, curves.items()):
        style(panel)
        draw_stack(panel, centres, means, high)
        panel.set_title(titles[run], color=INK, fontsize=10)
    handles = [Line2D([], [], color=INK, lw=1.2, label="Total")]
    handles += [Patch(color=PARTS[p][0], alpha=0.85, label=PARTS[p][1]) for p in reversed(PARTS)]
    legend = fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
                        fontsize=9, title="Parts of the training loss", title_fontsize=11)
    legend.get_title().set_color(INK)
    fig.supxlabel("Training step (log scale)", color=INK, fontsize=10)
    fig.supylabel("Loss, mean of a bin of steps (no unit)", color=INK, fontsize=10)
    for sub in ("results", "plots"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    write_table(a.out / "results" / "loss_parts_binned.tsv", curves)
    fig.savefig(a.out / "plots" / "loss_composition.png", dpi=130)
    plt.close(fig)
    print(f"wrote {a.out}/results/loss_parts_binned.tsv and {a.out}/plots/loss_composition.png")


if __name__ == "__main__":
    main()
