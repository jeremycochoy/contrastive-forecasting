"""Compile the trial of #486: the score, the loss and the speed of each head.

Reads the folder of train_trial.sh and score_trial.sh, and the control head
of #425 (the transformer head of the same backbone, 30k steps). It stops, with
the names, when one of the 15 heads (5 variations x 3 seeds) is not complete:
a file is missing, or the score is not that of the 97 configs of the control
head. So each mean is over the same seeds and the same configs. Writes into
the report folder:
  results/trial_scores.csv      one line for each head, then the control head
  results/trial_variations.csv  the mean and the standard deviation of each
                                variation over its head seeds
  plots/trial_mase_by_horizon.png  for each config, the MASE of a head divided
                                by the MASE of the control head, against the
                                horizon in patches of 16 values

The columns of trial_scores.csv:
  gm_mase, gm_crps   geometric mean over the configs of the metric divided by
                     the metric of Seasonal Naive (src/gift_scores.py)
  train_loss         mean of the training loss over the last 1,000 steps. With
                     rolled copies it is the mean over the copies.
  train_loss_f0      the same for the loss on f^(0) only
  steps_per_second, train_seconds, jobs
                     the steps per second and the wall time of the process
                     that trained the head, and the heads of that process
  compute_steps_per_second, compute_seconds
                     the cost of this head alone: its backbone passes and its
                     own steps, with no wait for the stream. For the control
                     head, from the speed probe on the machine of the trial
                     (the folder probe_sync). The probe of commit 29a4a81f (the
                     folder probe) did not wait for the GPU: no line reads it.
  eval_seconds       the sum of the times of the configs in the eval log
  device             the machine of the training. The control head has its
                     train and eval times from its box.

Usage:     python3 compile_trial.py [--base <folder>] [--out <report folder>]
A dry run: the same with --steps 4 --configs 2
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path[:0] = [str(REPO), str(HERE)]

from make_jobs import SEEDS, TRIAL, head_tag  # noqa: E402
from src.gift_scores import (CRPS_COLUMN, MASE_COLUMN,  # noqa: E402
                             gm_relative_mase, read_column)

BASE = Path("/home/jupyter/cf_runs/cf-486/trial")
NAIVE = REPO / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
RUN = ("g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_"
       "rollfix_wu10k")
NAME = f"{RUN}_bb166k"                 # the backbone in a tag (trial_env.sh)
HP64 = Path("/home/jupyter/cf_runs/hp64/ff")
CONTROL = HP64 / "heads" / "eval" / f"{RUN}_bb166k_h30k_control"
CONTROL_LOG = (HP64 / "results_box_1124g320cd" / "waves"
               / "multi_bb166k_1126_111234_3GUS" / "train.log")
PROBE = "probe_sync"                   # the speed probe of train_trial.sh
CONFIGS = 97
LAST = 1000
PATCH = 16
# The columns of trial_variations.csv that get a mean and a deviation.
MEANS = ["gm_mase", "gm_crps", "train_loss", "train_loss_f0",
         "compute_steps_per_second", "eval_seconds"]


def trial_heads(steps):
    """``(tag, variation, seed)`` of each of the 15 heads of the trial."""
    return [(head_tag(NAME, steps, v, s), v, s) for v in TRIAL for s in SEEDS]


def config_problems(table, reference, count):
    """Why a result table is not that of ``count`` configs of ``reference``."""
    configs = read_column(table, MASE_COLUMN).keys()
    other = ", ".join(sorted(configs - reference))
    return [problem for problem, found in (
        (f"{len(configs)} configs, not {count}", len(configs) != count),
        (f"not in the control head: {other}", other)) if found]


def head_problems(folder, reference, count):
    """Why a head is not complete: a file that this script reads is missing,
    or the configs of the score are not those of the control head."""
    table, run = folder / "gift" / "all_results.csv", f"qhead_{folder.name}"
    names = ("gift/all_results.csv", "gift/shard_0/shard.log",
             f"{run}_losses.csv", f"{run}_speed.json")
    problems = [f"no {name.replace(run, 'qhead')}" for name in names
                if not (folder / name).is_file()]
    if table.is_file():
        problems += config_problems(table, reference, count)
    return problems


def check_trial(base, control, steps, count):
    """SystemExit with the name of each head that is not complete. ``count``
    is the number of configs of each head: 97, or fewer in a dry run."""
    table = control / "gift" / "all_results.csv"
    reference = read_column(table, MASE_COLUMN).keys()
    problems = {"control": config_problems(table, reference, CONFIGS)}
    probes = list((base / PROBE).glob("*/*_speed.json"))
    if len(probes) != 1:
        problems["control"].append(
            f"{len(probes)} speed probes in {base / PROBE}, not 1")
    for tag, variation, seed in trial_heads(steps):
        problems[f"{variation}_s{seed}"] = head_problems(
            base / "heads" / tag, reference, count)
    lines = [f"{name}: {', '.join(x)}" for name, x in problems.items() if x]
    if lines:
        raise SystemExit("The trial is not complete:\n  " + "\n  ".join(lines))


def scores(gift):
    """The geometric means of one eval folder."""
    out = {"configs": len(read_column(gift / "all_results.csv", MASE_COLUMN))}
    for name, column in (("gm_mase", MASE_COLUMN), ("gm_crps", CRPS_COLUMN)):
        out[name] = gm_relative_mase(
            read_column(gift / "all_results.csv", column),
            read_column(NAIVE, column))
    return out


def eval_seconds(gift):
    """The sum of the time of each config, from the logs of the shards."""
    line = re.compile(r"^\s+\[ *\d+/\d+\] (\S+)\s+MASE=.*\(([\d.]+)s\)", re.M)
    seconds = {}
    for log in gift.glob("shard_*/shard.log"):
        seconds.update((c, float(s)) for c, s in line.findall(log.read_text()))
    return sum(seconds.values()) if seconds else None


def losses(path):
    """The mean of the loss over the last steps of a run, on every copy and
    on f^(0)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))[-LAST:]
    f0 = "loss_f0" if "loss_f0" in rows[0] else "loss"
    return {"train_loss": statistics.fmean(float(r["loss"]) for r in rows),
            "train_loss_f0": statistics.fmean(float(r[f0]) for r in rows)}


def speed(record):
    """The columns of one ``<run>_speed.json``."""
    parts = (record["pass_seconds"], record["head_seconds"])
    return {"params": record["head_params"], "steps": record["steps"],
            "steps_per_second": record["steps_per_second"],
            "train_seconds": record["seconds"], "jobs": record["jobs"],
            "compute_steps_per_second": record["compute_steps_per_second"],
            "compute_seconds": None if None in parts else sum(parts),
            "device": record["device"]}


def head_line(folder, variation, seed):
    """The line of one scored head."""
    tag = folder.name
    return {"head": tag, "variation": variation, "seed": seed,
            **scores(folder / "gift"),
            **losses(folder / f"qhead_{tag}_losses.csv"),
            **speed(json.loads(
                (folder / f"qhead_{tag}_speed.json").read_text())),
            "eval_seconds": eval_seconds(folder / "gift")}


def control_line(control, log, probe):
    """The line of the control head. Its speed on the trial machine comes
    from the one speed probe, scaled to the 30k steps of the head."""
    text = log.read_text()
    (path,) = control.glob("qhead_*_losses.csv")
    steps = sum(1 for _ in open(path)) - 1
    params = re.search(r"Forecasting head .*: ([\d,]+) trainable", text)[1]
    rate = float(re.findall(r"steps: ([\d.]+) steps/s since the start", text)[-1])
    line = {"head": control.name, "variation": "control", "seed": "20260722",
            **scores(control / "gift"), **losses(path),
            "params": int(params.replace(",", "")), "steps": steps,
            "steps_per_second": rate, "train_seconds": steps / rate, "jobs": 1,
            "eval_seconds": eval_seconds(control / "gift"),
            "device": "RTX 5090, the box of #425"}
    (path,) = probe.glob("*/*_speed.json")
    compute = json.loads(path.read_text())["compute_steps_per_second"]
    return dict(line, compute_steps_per_second=compute,
                compute_seconds=steps / compute)


def variation_lines(lines):
    """One line for each variation: the mean and the sample standard
    deviation over its heads."""
    out = []
    for variation in dict.fromkeys(line["variation"] for line in lines):
        heads = [x for x in lines if x["variation"] == variation]
        row = {"variation": variation, "heads": len(heads),
               "params": heads[0]["params"]}
        for name in MEANS:
            values = [h.get(name) for h in heads if h.get(name) is not None]
            row[name] = statistics.fmean(values) if values else None
            row[f"{name}_std"] = (statistics.stdev(values)
                                  if len(values) > 1 else None)
        out.append(row)
    return out


def horizon_patches(config):
    """The horizon of a config in patches, from its name
    ``<dataset>/<freq>/<term>`` and the lengths of GIFT-Eval."""
    from gift_eval.data import M4_PRED_LENGTH_MAP, PRED_LENGTH_MAP, Term
    dataset, freq, term = config.split("/")
    lengths = M4_PRED_LENGTH_MAP if dataset.startswith("m4_") else PRED_LENGTH_MAP
    return math.ceil(Term(term).multiplier * lengths[freq[-1]] / PATCH)


def ratios(base, lines, control):
    """``{variation: {config: ratio}}``: the MASE of each config divided by
    the MASE of the control head, the geometric mean over the heads of a
    variation."""
    reference = read_column(control / "gift" / "all_results.csv", MASE_COLUMN)
    logs = {}
    for line in lines:
        mase = read_column(base / "heads" / line["head"] / "gift"
                           / "all_results.csv", MASE_COLUMN)
        per_config = logs.setdefault(line["variation"], {})
        for config, value in mase.items():
            per_config.setdefault(config, []).append(
                math.log(value / reference[config]))
    return {v: {c: math.exp(statistics.fmean(x)) for c, x in configs.items()}
            for v, configs in logs.items()}


def by_horizon(per_config):
    """``[(patches, geometric mean of the ratios, count)]``, in order."""
    groups = {}
    for config, ratio in per_config.items():
        groups.setdefault(horizon_patches(config), []).append(math.log(ratio))
    return [(h, math.exp(statistics.fmean(x)), len(x))
            for h, x in sorted(groups.items())]


ZOOM = (0.93, 1.12)                    # the range of the zoomed row
TICKS = (0.9, 1, 1.25, 1.5, 2)         # the full row
ZOOM_TICKS = (0.95, 1, 1.05, 1.1)      # the zoomed row


def clipped(ax, xs, ys, zoom, style):
    """The points inside ``zoom`` as dots, and each point outside it as a
    triangle on the edge of the range."""
    for marker, keep in (
            ("o", [(x, y) for x, y in zip(xs, ys)
                   if zoom[0] <= y <= zoom[1]]),
            ("^", [(x, zoom[1]) for x, y in zip(xs, ys) if y > zoom[1]]),
            ("v", [(x, zoom[0]) for x, y in zip(xs, ys) if y < zoom[0]])):
        if keep:
            ax.plot([x for x, _ in keep], [y for _, y in keep], marker,
                    clip_on=marker == "o", **style)


def panel(ax, title, per_config, zoom=None):
    """One variation: a dot for each config, the geometric mean of each
    horizon, and the level of the control head. The horizons are in order,
    with the number of configs of each one under it. With ``zoom``, a point
    outside the range becomes a triangle on the edge."""
    means = by_horizon(per_config)
    place = {h: i for i, (h, _, _) in enumerate(means)}
    ax.axhline(1.0, color="#666666", lw=1.2, zorder=1, label="control head")
    series = (
        ([place[horizon_patches(c)] for c in per_config],
         list(per_config.values()), "one config",
         dict(ms=5, mfc="#9dc8f7", mec="white", mew=0.6, zorder=2)),
        (list(place.values()), [r for _, r, _ in means],
         "geometric mean of the configs of a horizon",
         dict(ms=9, color="#257de0", mec="white", mew=1.5, zorder=3)))
    for xs, ys, label, style in series:
        if zoom is None:
            ax.plot(xs, ys, "o", label=label, **style)
        else:
            clipped(ax, xs, ys, zoom, style)
    if title:
        ax.set_title(title, fontsize=10, color="#191919", loc="left")
    ax.set_yscale("log")
    ax.set_xticks(list(place.values()), [f"{h}\n({n})" for h, _, n in means],
                  fontsize=8)
    ax.minorticks_off()


def row_marks(ax, label, ticks):
    low, high = ax.get_ylim()
    marks = [t for t in ticks if low <= t <= high]
    ax.set_yticks(marks, [f"{t:g}" for t in marks])
    ax.set_ylabel(label, color="#666666")


def figure(by_variation, path):
    """Small multiples: one panel for each variation. The first row has the
    full range, and the second row the range of ``ZOOM``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(by_variation), sharey="row",
                             squeeze=False,
                             figsize=(3.3 * len(by_variation), 7.4))
    for row, zoom in zip(axes, (None, ZOOM)):
        for ax, (variation, per_config) in zip(row, by_variation.items()):
            panel(ax, variation if zoom is None else None, per_config, zoom)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.tick_params(colors="#666666")
            if zoom:
                ax.set_ylim(zoom)
                ax.set_xlabel("horizon in patches (configs)", color="#666666")
    row_marks(axes[0][0], "MASE divided by the MASE of the control head",
              TICKS)
    row_marks(axes[1][0],
              "MASE divided by the MASE\nof the control head (zoom)",
              ZOOM_TICKS)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def write_csv(lines, path):
    """One column for each key of the lines, floats with 6 digits."""
    columns = list(dict.fromkeys(k for line in lines for k in line))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns, restval="")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v
                          for k, v in line.items()} for line in lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=HERE.parent)
    p.add_argument("--control", type=Path, default=CONTROL)
    p.add_argument("--control-log", type=Path, default=CONTROL_LOG)
    p.add_argument("--steps", type=int, default=30000,
                   help="the steps of the heads, in their tags")
    p.add_argument("--configs", type=int, default=CONFIGS,
                   help="the configs of each head (a dry run scores fewer)")
    a = p.parse_args(argv)
    check_trial(a.base, a.control, a.steps, a.configs)
    lines = [head_line(a.base / "heads" / tag, variation, seed)
             for tag, variation, seed in trial_heads(a.steps)]
    control = control_line(a.control, a.control_log, a.base / PROBE)
    write_csv(lines + [control], a.out / "results" / "trial_scores.csv")
    write_csv(variation_lines(lines + [control]),
              a.out / "results" / "trial_variations.csv")
    figure(ratios(a.base, lines, a.control),
           a.out / "plots" / "trial_mase_by_horizon.png")
    print(f"{len(lines)} heads of {a.configs} configs and the control head -> "
          f"{a.out}")


if __name__ == "__main__":
    main()
