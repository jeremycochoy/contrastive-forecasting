"""The GM-Relative MASE of dark green trained on the data of the Timestral composite run
(#489) per GIFT-Eval domain and dataset, against the two dark green trainings, as radars.

The value of a group (a domain, or a dataset): the geometric mean, over its configurations,
of the MASE of the run divided by the MASE of the seasonal naive. The ring at 1.0 is the
seasonal naive. Closer to the centre is better. The dataset of a configuration is the name
before the first "/".

Inputs (read only):
  - The run and its cooldown: results/per_config/<run>_bb<k>k.csv of this report.
  - The two dark green trainings: their result rows in the score folders of #425 (seed 1)
    and #482 (seed 2), heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv.
  - The two dark green cooldowns: their result rows in the score folders of #425.
  - The seasonal naive: paper/data/gift_eval/seasonal_naive.csv.
A stop with other than the 97 configurations in a file stops the script.

Outputs:
  plots/radar_domains.png        one per-domain radar per stop of the run, one domain
                                 order in all the panels (the mean over the stops and
                                 the series), with results/radar_domains.txt
  plots/radar_166k.png           the per-dataset and the per-domain radar at 166k
  results/radar_166k.txt         the values of the radars at 166k
  plots/radar_cooldown_166k.png  the same two radars for the 3 cooldowns at 166k,
                                 with results/radar_cooldown_166k.txt (only when the
                                 per-config file of the cooldown exists)
Usage: python3 radar.py [--seed1 <eval folder>] [--seed2 <eval folder>]
                        [--cd1 <eval folder>] [--cd2 <eval folder>] [--out <folder>]
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUN = "g166b_w320e6f6_timestral_mix"
STOPS = [10, 25, 50, 75, 100, 125, 150, 166]
SEED1 = ("/home/jupyter/cf_runs/hp64/ff/heads/eval/g166b_w320e6f6_lr1em3_tau99995_bs256_"
         "rep01_sigfix_ss_sphere_align10_rollfix_wu10k_bb{k}k_h30k_control")
SEED2 = "/home/jupyter/cf_runs/cf-482/ff/heads/eval/g166b_w320e6f6_ab00_ref_seed2_bb{k}k_h30k_control"
CD_RUN = RUN + "_cd125to1em6"
CD1 = ("/home/jupyter/cf_runs/hp64/ff/heads/eval/g166b_w320e6f6_lr1em3_tau99995_bs256_"
       "rep01_sigfix_ss_sphere_align10_rollfix_wu10k_cd125to1em6_bb{k}k_h30k_control")
CD2 = ("/home/jupyter/cf_runs/hp64/ff/heads/eval/g166b_w320e6f6_lr1em3_tau99995_bs256_"
       "rep01_sigfix_ss_sphere_align10_rollfix_wu10k_cd125to1em6_seed2_bb{k}k_h30k_control")
NAIVE = REPO / "paper" / "data" / "gift_eval" / "seasonal_naive.csv"
MASE = "eval_metrics/MASE[0.5]"
CONFIGS = 97
GREEN, BLUE, INK, GREY = "#1b7837", "#257de0", "#191919", "#666666"
# series -> (hue, line style, marker). The hues of plot_scores.py.
STYLE = {"Dark green, seed 1": (GREEN, "-", "o"), "Dark green, seed 2": (GREEN, (0, (4, 2)), "s"),
         "Timestral data": (BLUE, "-", "D"),
         "Dark green, cooldown 1": (GREEN, "-", "o"),
         "Dark green, cooldown 2": (GREEN, (0, (4, 2)), "s"),
         "Timestral data, cooldown": (BLUE, "-", "D")}


def mase_rows(path):
    """{configuration: (MASE, domain)} of an all_results CSV."""
    with open(path) as f:
        rows = {r["dataset"]: (float(r[MASE]), r["domain"]) for r in csv.DictReader(f)}
    if len(rows) != CONFIGS:
        raise SystemExit(f"{path}: {len(rows)} configurations, not {CONFIGS}")
    return rows


def sources(a, k):
    """{series: its result rows} at one stop."""
    return {"Dark green, seed 1": mase_rows(Path(str(a.seed1).format(k=k)) / "gift" / "all_results.csv"),
            "Dark green, seed 2": mase_rows(Path(str(a.seed2).format(k=k)) / "gift" / "all_results.csv"),
            "Timestral data": mase_rows(a.per_config / f"{RUN}_bb{k}k.csv")}


def cooldown_sources(a):
    """{series: its result rows} of the 3 cooldowns at 166k."""
    return {"Dark green, cooldown 1": mase_rows(Path(str(a.cd1).format(k=166)) / "gift" / "all_results.csv"),
            "Dark green, cooldown 2": mase_rows(Path(str(a.cd2).format(k=166)) / "gift" / "all_results.csv"),
            "Timestral data, cooldown": mase_rows(a.per_config / f"{CD_RUN}_bb166k.csv")}


def gm(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def groups(rows, naive, key):
    """{group: GM-Relative MASE}: the configurations of each group of ``key``."""
    out = defaultdict(list)
    for config, (value, domain) in rows.items():
        out[key(config, domain)].append(value / naive[config][0])
    return {name: gm(v) for name, v in out.items()}


def dataset_of(config, domain):
    return config.split("/")[0]


def domain_of(config, domain):
    return domain


def bell(series):
    """The spokes with the largest mean log value first, then down each side."""
    names = sorted(next(iter(series.values())))
    mean = {d: np.mean([math.log(v[d]) for v in series.values()]) for d in names}
    order = sorted(names, key=mean.get, reverse=True)
    return order[:1] + order[1::2] + order[2::2][::-1]


def domain_panels(a, naive):
    """[(stop, {series: {domain: GM-Relative MASE}})] at each stop."""
    return [(k, {name: groups(rows, naive, domain_of) for name, rows in sources(a, k).items()})
            for k in STOPS]


def domain_order(panels):
    """One bell order of the domains for all the panels: the mean over the stops and series."""
    merged = {f"{name} {k}k": vals for k, series in panels for name, vals in series.items()}
    return bell(merged)


def draw(ax, series, order, title, label_size=9, title_pad=30):
    ang = [i / len(order) * 2 * math.pi for i in range(len(order))]
    for name, vals in series.items():
        hue, dash, marker = STYLE[name]
        v = [vals[d] for d in order]
        ax.plot(ang + ang[:1], v + v[:1], color=hue, ls=dash, lw=2.0, marker=marker, ms=5,
                mec="white", mew=0.9, label=name, zorder=3 if hue == BLUE else 2)
    ax.plot(np.linspace(0, 2 * math.pi, 200), [1.0] * 200, color="#8a8a8a", ls=(0, (2, 2)),
            lw=1.3, zorder=2)
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rscale("log")
    low = min(v[d] for v in series.values() for d in order) * 0.82
    high = max(max(v[d] for v in series.values() for d in order) * 1.12, 1.15)
    ax.set_ylim(low, high)
    ticks = [t for t in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) if low < t < high]
    ax.set_yticks(ticks)
    ax.set_yticklabels([])
    label_angle = math.pi if len(order) % 2 else math.pi + math.pi / len(order)
    for t in ticks:
        ax.text(label_angle, t, f"{t:g}", fontsize=7.5, color=GREY, zorder=10, ha="center",
                va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(ang)
    ax.set_xticklabels(order, fontsize=label_size, color=INK)
    for text, a in zip(ax.get_xticklabels(), ang):
        s = math.sin(a)
        text.set_horizontalalignment("center" if abs(s) < 0.05 else "left" if s > 0 else "right")
    ax.tick_params(axis="x", pad=7)
    ax.grid(color="#dddddd", lw=0.7)
    ax.set_title(title, fontsize=11, color=INK, pad=title_pad)


def legend(fig, ax, columns):
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#8a8a8a", ls=(0, (2, 2)), lw=1.3))
    labels.append("Seasonal naive (1.0)")
    fig.legend(handles, labels, loc="lower center", ncol=columns, frameon=False, fontsize=10)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def plot_domains(a, panels, order):
    """One per-domain radar per stop, with one domain order in all the panels."""
    path = a.out / "results" / "radar_domains.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# GM-Relative MASE per domain at each stop: the values of the radars (radar.py)\n")
    for k, series in panels:
        write_values(series, "domain", path, stop=f"{k}k")
    fig, axes = plt.subplots(2, 4, figsize=(19.5, 10.6), subplot_kw=dict(polar=True), dpi=110)
    for ax, (k, series) in zip(axes.flat, panels):
        draw(ax, series, order, f"{k}k steps", label_size=8, title_pad=24)
    legend(fig, axes.flat[0], 4)
    fig.suptitle("GM-Relative MASE per domain at each stop (closer to the centre is better)",
                 fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, a.out / "plots" / "radar_domains.png")


def write_values(series, name, path, stop="166k"):
    """One line per group at one stop: the three series, and the side of the 2 references."""
    with open(path, "a") as f:
        f.write(f"\n## GM-Relative MASE per {name} at {stop} steps "
                f"({', '.join(series)}, side)\n")
        labels = list(series)
        for group in sorted(series[labels[-1]]):
            one, two, run = (series[label][group] for label in labels)
            side = ("above both" if run > max(one, two)
                    else "below both" if run < min(one, two) else "between")
            f.write(f"{group}\t{one:.4f}\t{two:.4f}\t{run:.4f}\t{side}\n")


def plot_166k(a, naive, order, rows, stem, title):
    """The per-dataset and the per-domain radar at 166k, domains in the fixed order."""
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 8.0), subplot_kw=dict(polar=True), dpi=110)
    path = a.out / "results" / f"{stem}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title.split(' (')[0]}: the values of the radars (radar.py)\n")
    for ax, (key, name) in zip(axes, [(dataset_of, "dataset"), (domain_of, "domain")]):
        series = {label: groups(r, naive, key) for label, r in rows.items()}
        count = len(next(iter(series.values())))
        write_values(series, name, path)
        draw(ax, series, bell(series) if name == "dataset" else order,
             f"Per {name} ({count} {name}s)", title_pad=34)
    legend(fig, axes[0], 4)
    fig.suptitle(title, fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    save(fig, a.out / "plots" / f"{stem}.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed1", default=SEED1, help="the eval folder pattern of seed 1")
    p.add_argument("--seed2", default=SEED2, help="the eval folder pattern of seed 2")
    p.add_argument("--cd1", default=CD1, help="the eval folder pattern of cooldown 1")
    p.add_argument("--cd2", default=CD2, help="the eval folder pattern of cooldown 2")
    p.add_argument("--per-config", type=Path, default=HERE.parent / "results" / "per_config")
    p.add_argument("--naive", type=Path, default=NAIVE)
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    a = p.parse_args(argv)
    with open(a.naive) as f:
        naive = {r["dataset"]: (float(r[MASE]), r["domain"]) for r in csv.DictReader(f)}
    panels = domain_panels(a, naive)
    order = domain_order(panels)
    plot_domains(a, panels, order)
    plot_166k(a, naive, order, sources(a, 166), "radar_166k",
              "GM-Relative MASE at 166k steps (closer to the centre is better)")
    if (a.per_config / f"{CD_RUN}_bb166k.csv").is_file():
        plot_166k(a, naive, order, cooldown_sources(a), "radar_cooldown_166k",
                  "GM-Relative MASE of the cooldowns at 166k steps "
                  "(closer to the centre is better)")
    else:
        print(f"no {a.per_config / f'{CD_RUN}_bb166k.csv'}: no cooldown radar")


if __name__ == "__main__":
    main()
