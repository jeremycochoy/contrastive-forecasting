"""The figures of issue #525, from the latents of extract.py and the results of analyse.py.

    python3 plots.py --latents <folder> --results <folder> --out <plots folder>

- views_<label>.png, for the labels of analyse.VIEWS (domain, frequency, term, observed): the latent of each model in
  3 panels, all the classes together with one color and one marker for each class (the request of the user,
  2026-12-21). PCA, PC1 against PC2 and PC3 against PC4. Then LDA (latent_metrics.lda_view): fit on half of the series,
  drawn on the windows of the other half.
- pca_dataset.png: the PCA of each latent for the 28 datasets, in small multiples. Each row of panels shows at most 3
  datasets in color over all the windows in gray.
- spectrum.png: the eigenvalues of the covariance of each latent, then RankMe after each state in 2 panels on one scale
  (the 3 L_align models, the 2 Timestral models), with marks on the latent and on the states that feed no forecast
  (models.NO_FORECAST).
- probes.png: the balanced accuracy of the probes on held-out series, with the bootstrap interval. The domain probes on
  held-out datasets: the mean and the standard deviation over random splits of the datasets, next to the mean of the
  same probes on the frequency alone (held_out_seeds.json, no kNN: analyse.FREQUENCY_PROBES).
- similarity.png: linear CKA with its interval, and the mutual kNN alignment with its chance level.
- cka_maps.png: the state x state CKA maps, each pair of models once in the upper triangle of a grid of the models.
- rotation.png: the mean cosine, the top-1 retrieval and R^2 of the rotation fit and of its 2 references.
- gift_eval_quality.png: the GIFT-Eval scores of each model at a context of 8,192 values (gift_eval_scores.json), next
  to RankMe and the RBF SVM probe of the dataset.

save writes each figure as a PNG with a palette of 256 colors. Each figure is WIDTH wide: each text is MIN_TEXT_PX high
or more when a GitHub page shows the figure PAGE_PX wide.
"""
import argparse
import io
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import latent_metrics as LM  # noqa: E402
import models  # noqa: E402
import samples  # noqa: E402
import score  # noqa: E402

# The reference palette of the dataviz method. Its slots in their order pass the color-blind checks for adjacent pairs
# (the bars and the lines of the 5 models), and slots 1 to 3 for all pairs (a scatter). The blue steps 250, 450 and 650
# make a ramp for ordered classes. The views take the 7 slots without orange, as the user asked. Some of their pairs are
# near for a color-blind reader: the marker of each class tells them apart.
INK, INK2, GRID, AXIS, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d9d9d9"
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
ORDINAL = ("#84b9f3", "#257de0", "#0f4a96")
VIEW_HUES = ("#257de0", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
MODEL_COLORS = dict(zip(models.MODELS, SLOTS))
PAIRS = ((0, 1), (2, 3))   # the PCA panels: PC1 against PC2, PC3 against PC4
LIMITS = (0.5, 99.5)       # the PCA axes show these percentiles of the windows
DPI = 110
PAGE_PX = 900              # the width of a figure on a GitHub page, in pixels
MIN_TEXT_PX = 10           # the smallest text at that width, in pixels
WIDTH = 11.0               # inches: a text of 9 points is then 10.2 pixels high on the page


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 9, "axes.titlecolor": INK, "legend.frameon": False, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, path):
    """Write the figure as a PNG with a palette of 256 colors or fewer (no dither), then close it. A view holds about 3
    times fewer bytes than in 24-bit color, with the same look."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=DPI, format="png")
    plt.close(fig)
    image = Image.open(buffer).convert("RGB")
    image.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def text_px(fig):
    """The size of the smallest visible text of the figure, in pixels, when a page shows the figure PAGE_PX wide."""
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return min(sizes) * PAGE_PX / (72 * fig.get_figwidth())


def pca(z, n=4):
    """(scores [windows, n], shares [n]): the first n principal components of z and their shares of the variance."""
    centered = z - z.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    return u[:, :n] * s[:n], s[:n] ** 2 / (s ** 2).sum()


def limits(values):
    low, high = np.percentile(values, LIMITS)
    margin = 0.08 * (high - low)
    return low - margin, high + margin


def chunks(names, size=3):
    """The names in consecutive groups of ``size`` names or fewer, with sizes as equal as possible."""
    return [list(part) for part in np.array_split(list(names), -(-len(names) // size))] if names else []


def dataset_rows(labels):
    """[(domain, datasets)]: the datasets of each domain, in groups of 3 or fewer."""
    rows = []
    for domain, part in labels.groupby("domain"):
        rows += [(domain, group) for group in chunks(sorted(part["dataset"].unique()))]
    return rows


def pca_panel(ax, scores, pair, classes, colors, values):
    """All the windows in gray, then the windows of each class in its color, the largest class first."""
    ax.scatter(scores[:, pair[0]], scores[:, pair[1]], s=0.4, c=GRAY, linewidths=0, rasterized=True)
    for name, color in sorted(zip(classes, colors), key=lambda item: -(values == item[0]).sum()):
        rows = values == name
        ax.scatter(scores[rows, pair[0]], scores[rows, pair[1]], s=1.5, c=color, alpha=0.8, linewidths=0,
                   rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(True)


# The margins of pca_dataset.png in inches: the names of the domains, the legends, the titles, the bottom. The gap
# between 2 panels, as a share of the side of a panel.
PCA_MARGINS, PCA_GAP = (0.3, 2.4, 0.85, 0.1), 0.06


def pca_figure(projections, labels):
    """The datasets: a row for each group of 3 datasets or fewer, a column for each model and PC pair. The name of a
    model goes over its 2 columns, the name of a domain at the middle of its rows. A fixed layout in inches: the
    panels are squares."""
    rows, values = dataset_rows(labels), labels["dataset"].to_numpy()
    columns = [(name, pair) for name in models.MODELS for pair in PAIRS]
    left, right, top, bottom = PCA_MARGINS
    side = (WIDTH - left - right) / (len(columns) + PCA_GAP * (len(columns) - 1))
    height = top + bottom + side * (len(rows) + PCA_GAP * (len(rows) - 1))
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(WIDTH, height), squeeze=False)
    fig.subplots_adjust(left=left / WIDTH, right=1 - right / WIDTH, top=1 - top / height, bottom=bottom / height,
                        wspace=PCA_GAP, hspace=PCA_GAP)
    for col, (name, pair) in enumerate(columns):
        scores = projections[name][0]
        axes[0, col].set_title(f"PC{pair[0] + 1}, PC{pair[1] + 1}", color=INK2)
        for row, (domain, classes) in enumerate(rows):
            pca_panel(axes[row, col], scores, pair, classes, SLOTS[:len(classes)], values)
            axes[row, col].set_xlim(limits(scores[:, pair[0]])), axes[row, col].set_ylim(limits(scores[:, pair[1]]))
    for col, name in enumerate(models.MODELS):   # the name of a model over its 2 columns
        first, last = axes[0, len(PAIRS) * col].get_position(), axes[0, len(PAIRS) * col + 1].get_position()
        fig.text((first.x0 + last.x1) / 2, first.y1 + 0.28 / height, name, ha="center", va="bottom", fontsize=10)
    for domain in dict.fromkeys(domain for domain, _ in rows):   # the rows of a domain follow each other
        spans = [axes[row, 0].get_position() for row, (name, _) in enumerate(rows) if name == domain]
        fig.text(spans[0].x0 - 0.08 / WIDTH, (spans[0].y1 + spans[-1].y0) / 2, domain, rotation=90, ha="right",
                 va="center", color=INK2)
    for row, (domain, classes) in enumerate(rows):
        handles = [Line2D([], [], ls="", marker="o", ms=6, color=c) for c in SLOTS[:len(classes)]]
        axes[row, -1].legend(handles, [f"{c} ({int((values == c).sum())})" for c in classes], loc="center left",
                             bbox_to_anchor=(1.04, 0.5), handletextpad=0.2, borderaxespad=0)
    fig.suptitle("PCA of each latent by dataset (gray: other windows)", x=0.01, y=1 - 0.06 / height, ha="left",
                 va="top", fontsize=10)
    return fig


VIEW_TITLES = {"domain": "domain", "frequency": "frequency (the 10 frequencies in 7 groups)",
               "term": "term (the 21 dataset-frequency pairs with 3 terms)",
               "observed_bin": "the count of observed values in the window"}


def view_classes(column, values):
    """(classes, colors, markers) of the view of a label: the classes in their order, with the ramp for an order."""
    order = {"frequency": list(dict.fromkeys(analyse.FREQUENCY_GROUPS.values())), "term": score.TERMS,
             "observed_bin": samples.OBSERVED_BINS}.get(column, sorted(set(values)))
    classes = [name for name in order if name in set(values)]
    colors = ORDINAL if column in ("term", "observed_bin") else VIEW_HUES
    return classes, colors[:len(classes)], MARKERS[:len(classes)]


VIEW_MARK = 4   # the area of a mark of a view, in square points


def class_scatter(ax, points, values, classes, colors, markers):
    """One color and one marker for each class, the largest class drawn first."""
    for i in sorted(range(len(classes)), key=lambda i: -(values == classes[i]).sum()):
        rows = values == classes[i]
        ax.scatter(points[rows, 0], points[rows, 1], s=VIEW_MARK, c=colors[i], marker=markers[i], alpha=0.6,
                   linewidths=0, rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(True)


def lda_panel(ax, z, values, groups, view):
    """The LDA view (latent_metrics.lda_view). With 2 classes, LDA gives 1 discriminant: y is then a random jitter. The
    title names the classes that the view drops. With fewer than 2 classes left, the panel says so."""
    try:
        test, points, accuracy, dropped = LM.lda_view(z, values, groups)
    except LM.TooFewClasses:
        ax.set_axis_off()
        ax.set_title("LDA: fewer than 2 classes\non both halves")
        return
    second = "LD2"
    if points.shape[1] == 1:
        points, second = np.column_stack([points[:, 0], np.random.default_rng(0).uniform(-1, 1, len(test))]), "jitter"
    class_scatter(ax, points, values[test], *view)
    ax.set(xlabel="LD1", ylabel=second)
    ax.set_title(f"LDA: balanced accuracy {accuracy:.0%}" + (f" (dropped: {', '.join(dropped)})" if dropped else ""))


def view_figure(projections, latent, labels, column):
    """The latent of each model (a column): PCA, PC1 against PC2 and PC3 against PC4, then LDA. latent: {model:
    [windows, width]}. None for a label with fewer than 2 classes."""
    rows, values = analyse.view_labels(labels, column)
    view, groups = view_classes(column, values), labels["group"].to_numpy()[rows]
    if len(view[0]) < 2:
        return None
    fig, axes = plt.subplots(3, len(models.MODELS), figsize=(WIDTH, 8.6), layout="constrained")
    for col, name in enumerate(models.MODELS):
        scores, shares = projections[name][0][rows], projections[name][1]
        for row, (a, b) in enumerate(PAIRS):
            ax = axes[row, col]
            class_scatter(ax, scores[:, [a, b]], values, *view)
            ax.set_xlim(limits(scores[:, a])), ax.set_ylim(limits(scores[:, b]))
            ax.set(xlabel=f"PC{a + 1} ({shares[a]:.0%} of the variance)", ylabel=f"PC{b + 1} ({shares[b]:.0%})")
        axes[0, col].set_title(name, fontsize=10)
        lda_panel(axes[2, col], latent[name][rows], values, groups, view)
    classes, colors, markers = view
    handles = [Line2D([], [], ls="", marker=m, ms=7, color=c) for c, m in zip(colors, markers)]
    fig.legend(handles, [f"{c} ({int((values == c).sum()):,})" for c in classes], loc="outside lower center",
               ncol=min(len(classes), 4))
    fig.suptitle(f"Latent of each model by {VIEW_TITLES[column]}: PCA and LDA (chance {1 / len(classes):.0%})",
                 fontsize=10)
    return fig


NO_PATH_MARK = "*"   # the mark of a state with no forecast path in cka_maps.png and in spectrum.png


def short_name(state, latent):
    """The tick label of a state: "latent", the number of a layer or a block, or out_norm. A state with no forecast
    path (models.NO_FORECAST) gets NO_PATH_MARK."""
    if state == latent:
        return "latent"
    short = state.split(",")[0].replace("layer ", "").replace("block ", "")
    return short + NO_PATH_MARK if models.NO_FORECAST in state else short


def rankme_marks(ax, q, color, name, position):
    """RankMe after each state of a model (a quality.json entry ``q``) at the x of ``position`` ({state: x}): a line, a
    large diamond on the latent (gid "latent"), a hollow dot on each state with no forecast path (gid "no forecast
    path"), a dot on each other state."""
    x, y = np.array([position[state] for state in q["layers"]]), np.array(q["rankme_layers"])
    latent = np.array([state == q["latent"] for state in q["layers"]])
    no_path = np.array([models.NO_FORECAST in state for state in q["layers"]])
    ax.plot(x, y, color=color, lw=2, label=name)
    ax.scatter(x[~latent & ~no_path], y[~latent & ~no_path], s=25, color=color, zorder=3)
    if no_path.any():
        ax.scatter(x[no_path], y[no_path], s=25, facecolors="white", edgecolors=color, linewidths=1.5, zorder=3,
                   label=name, gid="no forecast path")
    ax.scatter(x[latent], y[latent], s=80, marker="D", color=color, edgecolors=INK, linewidths=1, zorder=4, label=name,
               gid="latent")


def rankme_panel(ax, quality, names):
    """RankMe after each state of the models ``names``, x = the states of the longest pass (short_name). A model with
    fewer states has no point at the states that it misses: its line crosses them."""
    longest = max((quality[name] for name in names), key=lambda q: len(q["layers"]))
    position = {state: i + 1 for i, state in enumerate(longest["layers"])}
    for name in names:
        rankme_marks(ax, quality[name], MODEL_COLORS[name], name, position)
    ax.set_xticks(list(position.values()), [short_name(state, longest["latent"]) for state in position], rotation=90)


def spectrum_figure(quality):
    """The eigenvalues of the covariances, then RankMe after each state: the 3 L_align models and the 2 Timestral
    models apart, on one y scale."""
    fig, (left, *panels) = plt.subplots(1, 3, figsize=(WIDTH, 4.6), gridspec_kw={"width_ratios": (1.5, 1, 1)})
    for name in models.MODELS:
        q = quality[name]
        eig = np.array(q["spectrum"])
        left.plot(np.arange(1, len(eig) + 1), eig / eig.sum(), color=MODEL_COLORS[name], lw=2,
                  label=f"{name} (RankMe {q['rankme']:.1f} of {q['width']})")
    left.set(yscale="log", xlabel="eigenvalue index", ylabel="share of the variance",
             title="Eigenvalues of the covariance of each latent")
    groups = (models.MODELS[:3], models.MODELS[3:])
    titles = ("RankMe after each state:\nthe 3 L_align models", "RankMe after each state:\nthe 2 Timestral models")
    for ax, names, title in zip(panels, groups, titles):
        rankme_panel(ax, quality, names)
        ax.set(xlabel="state, in the order of the pass", ylabel="RankMe", title=title)
    low = min(ax.get_ylim()[0] for ax in panels)
    high = max(ax.get_ylim()[1] for ax in panels)
    for ax in (left, *panels):
        ax.grid(True, axis="y")
        ax.legend(handles=ax.lines)
    for ax in panels:
        ax.set_ylim(low, high)
    fig.text(0.01, 0.005, f"Diamond: the latent. Hollow dot and {NO_PATH_MARK}: {models.NO_FORECAST}.", color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


PROBE_NAMES = {"lda": "LDA", "logistic": "logistic regression", "linear_svm": "linear SVM", "rbf_svm": "RBF SVM",
               "knn": "kNN (cosine, k = 10)"}


def probe_bars(ax, values, errors, chance):
    """The probes of PROBE_NAMES (rows), one bar for each model with its error bar, and chance (dashed). values and
    errors: {model: [one value for each probe]}, errors as the xerr of barh."""
    n = len(models.MODELS)
    height = 0.84 / n
    for i, name in enumerate(models.MODELS):
        ax.barh(np.arange(len(PROBE_NAMES)) + (i - (n - 1) / 2) * height, values[name], height * 0.85,
                xerr=errors[name], color=MODEL_COLORS[name], ecolor=INK2, error_kw={"lw": 1}, label=name)
    ax.axvline(chance, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.set_yticks(np.arange(len(PROBE_NAMES)), list(PROBE_NAMES.values()))
    ax.set_xlim(0, 1)
    ax.grid(True, axis="x")


def probe_panel(ax, quality, label):
    """The 5 probes of a label, the bootstrap interval as error bars."""
    rows = {name: [quality[name]["probes"][label]["probes"][p] for p in PROBE_NAMES] for name in models.MODELS}
    info = quality[models.MODELS[0]]["probes"][label]
    probe_bars(ax, {name: [r["accuracy"] for r in rs] for name, rs in rows.items()},
               {name: np.array([[r["accuracy"] - r["low"], r["high"] - r["accuracy"]] for r in rs]).T
                for name, rs in rows.items()}, info["chance"])
    ax.set_title(f"{label} ({info['classes']} classes), error bars: 95 % interval", loc="left")


BASELINE_LABEL = "the same probe on the frequency alone"


def baseline_marks(ax, accuracy):
    """A black mark across the bars of each probe of ``accuracy`` ({probe: accuracy}) at the accuracy of that probe on
    the frequency alone."""
    y = np.array([list(PROBE_NAMES).index(p) for p in accuracy])
    ax.vlines(list(accuracy.values()), y - 0.45, y + 0.45, color=INK, lw=2.5, label=BASELINE_LABEL, zorder=3)


def seeds_panel(ax, seeds):
    """The domain probes on held-out datasets over the kept splits of held_out_seeds.json: the mean of each model, the
    standard deviation as error bars, and the mean of the frequency alone on its probes (baseline_marks)."""
    summary, splits = seeds["summary"], [seeds["fits"][analyse.FREQUENCY][s] for s in seeds["kept_seeds"]]
    statistic = lambda key: {name: [summary[name][p][key] for p in PROBE_NAMES] for name in models.MODELS}
    probe_bars(ax, statistic("accuracy"), statistic("accuracy_std"), np.mean([s["chance"] for s in splits]))
    baseline_marks(ax, {p: row["accuracy"] for p, row in summary[analyse.FREQUENCY].items()})
    ax.set_title(f"{analyse.HELD_OUT}: mean ± std over {len(splits)} splits", loc="left")


# The panels of probes.png, row by row: the domain probe on held-out datasets goes below the domain probe by series.
# The legend goes in the free place (None).
PROBE_PANELS = ("dataset", "frequency", "term", "domain", None, analyse.HELD_OUT)


def probes_figure(quality, seeds):
    """The probes of each label. The domain on held-out datasets: the random splits of held_out_seeds.json, with the
    frequency baseline. Its panel goes away when no split keeps 2 classes (run.sh --smoke)."""
    kept = lambda label: (bool(seeds["summary"]) if label == analyse.HELD_OUT
                          else "skipped" not in quality[models.MODELS[0]]["probes"][label])
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 13), sharex=True, sharey=True)
    panels = {label: ax for ax, label in zip(axes.flat, PROBE_PANELS) if label and kept(label)}
    for label, ax in panels.items():
        if label == analyse.HELD_OUT:
            seeds_panel(ax, seeds)
        else:
            probe_panel(ax, quality, label)
    for ax in set(axes.flat) - set(panels.values()):
        ax.set_visible(False)
    for column in axes.T:   # the lowest panel of each column shows the x axis
        for lowest in [ax for ax in column if ax.get_visible()][-1:]:
            lowest.xaxis.set_tick_params(labelbottom=True)
            lowest.set_xlabel("balanced accuracy on the windows of held-out series or datasets")
    for row in axes:   # the first panel of each row shows the names of the probes
        for first in [ax for ax in row if ax.get_visible()][:1]:
            first.yaxis.set_tick_params(labelleft=True)
    axes[0, 0].invert_yaxis()   # the axes share y: one inversion
    fig.tight_layout()
    handles, names = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, lw=1.5, ls=(0, (6, 4))))
    names.append("chance")
    if analyse.HELD_OUT in panels:
        handles.append(Line2D([], [], ls="", marker="|", ms=14, mew=2.5, color=INK))
        names.append(BASELINE_LABEL)
    free = axes.flat[PROBE_PANELS.index(None)].get_position()   # the free place, after the layout
    fig.legend(handles, names, loc="center", bbox_to_anchor=(free.x0 + free.width / 2, free.y0 + free.height / 2))
    return fig


def pair_group(a, b):
    """The group of a pair of models, for the rows of similarity.png and rotation.png: the 3 L_align runs among
    themselves (0), an L_align run and Timestral, our run (1), an L_align run and Timestral-5M, released (2), the 2
    Timestral models (3)."""
    timestral = [name for name in (a, b) if name not in models.MODELS[:3]]
    if len(timestral) == 2:
        return 3
    return {models.MODELS[3]: 1, models.MODELS[4]: 2}[timestral[0]] if timestral else 0


def group_rows(rows, pair):
    """(the rows sorted by the group of ``pair(row)``, the first row index of each group after the first): the row
    order of similarity.png and rotation.png, and the places of the lines between the groups."""
    ordered = sorted(rows, key=lambda row: pair_group(*pair(row)))
    groups = [pair_group(*pair(row)) for row in ordered]
    return ordered, [i for i in range(1, len(ordered)) if groups[i] != groups[i - 1]]


def similarity_figure(similarity):
    pairs, bounds = group_rows(similarity["pairs"], lambda p: (p["a"], p["b"]))
    names = [f"{p['a']}\nand {p['b']}" for p in pairs]
    y = np.arange(len(pairs))
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 0.62 * len(pairs) + 1.6), sharey=True)
    cka = np.array([p["cka"] for p in pairs])
    errors = np.array([[p["cka"] - p["cka_low"], p["cka_high"] - p["cka"]] for p in pairs]).T
    left.barh(y, cka, 0.45, xerr=errors, color=SLOTS[0], ecolor=INK, error_kw={"lw": 1})
    knn = np.array([p["mutual_knn"] for p in pairs])
    right.barh(y, knn, 0.45, color=SLOTS[0])
    chance = pairs[0]["mutual_knn_chance"]
    right.axvline(chance, color=INK2, lw=1.5, ls=(0, (6, 4)))
    right.text(chance, 0.5, f" chance {chance:.4f}", color=INK2, va="center")   # between 2 bars
    for ax, values, ends in ((left, cka, cka + errors[1]), (right, knn, knn)):
        for yy, v, end in zip(y, values, ends):
            ax.text(end + 0.015, yy, f"{v:.3f}", va="center", color=INK2)
        for bound in bounds:
            ax.axhline(bound - 0.5, color=AXIS, lw=0.8)
        ax.set_xlim(0, 1.15)
        ax.grid(True, axis="x")
    left.set(yticks=y, yticklabels=names, xlabel="linear CKA (95 % interval)\n1 = same up to a rotation and a scale",
             title="Linear CKA of the latents")
    right.set(xlabel="share of the 10 nearest windows of other series\nthat both latents give",
              title="Mutual kNN alignment")
    left.invert_yaxis()
    fig.tight_layout()
    return fig


# The layout of cka_maps.png in inches: the margins (left, right, top, bottom), the gap between 2 panels, the height of
# a panel over its width.
CKA_MARGINS, CKA_GAP, CKA_ASPECT = (0.1, 1.05, 1.35, 0.1), 0.1, 0.8


def cka_maps_figure(similarity):
    """The CKA maps in the upper triangle of a grid of the models: the panel of the row i and the column j holds the map
    of the model i (y) against the model j (x), each pair of models once, each model with itself on the diagonal. The
    names of the states (short_name) and of the models go on the top edge for the columns and on the right edge for
    the rows: the axes share x by column and y by row. The colorbar and the note go in the free lower left corner."""
    maps = {(m["a"], m["b"]): np.array(m["cka"]) for m in similarity["maps"]}
    short = {name: [short_name(state, similarity["latent"][name]) for state in states]
             for name, states in similarity["layers"].items()}
    n, (left, right, top, bottom) = len(models.MODELS), CKA_MARGINS
    side = (WIDTH - left - right - CKA_GAP * (n - 1)) / n
    height = top + bottom + CKA_ASPECT * side * n + CKA_GAP * (n - 1)
    fig, axes = plt.subplots(n, n, figsize=(WIDTH, height), sharex="col", sharey="row")
    fig.subplots_adjust(left=left / WIDTH, right=1 - right / WIDTH, top=1 - top / height, bottom=bottom / height,
                        wspace=CKA_GAP / side, hspace=CKA_GAP / (CKA_ASPECT * side))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    for i, j in itertools.product(range(n), range(n)):
        ax, a, b = axes[i, j], models.MODELS[i], models.MODELS[j]
        ax.set_visible(j >= i)
        if j < i:
            continue
        image = ax.imshow(maps[(a, b)], cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        ax.spines[["top", "right"]].set_visible(True)
        ax.tick_params(length=0, labelbottom=False, labelleft=False, labeltop=i == 0, labelright=j == n - 1)
    for k, name in enumerate(models.MODELS):   # the titles at one height, over the longest names of states
        axes[0, k].set_xticks(range(len(short[name])), short[name], rotation=90)
        axes[0, k].set_title(name, y=1 + 0.8 / (CKA_ASPECT * side))
        axes[k, n - 1].set_yticks(range(len(short[name])), short[name])
        axes[k, n - 1].yaxis.set_label_position("right")
        axes[k, n - 1].set_ylabel(name, rotation=270, va="bottom")
    corner = axes[n - 1, 0].get_position(), axes[n - 1, 1].get_position()
    cax = fig.add_axes([corner[0].x0, corner[0].y0 + 0.4 * corner[0].height, corner[1].x1 - corner[0].x0,
                        0.15 / height])
    fig.colorbar(image, cax=cax, orientation="horizontal", label="linear CKA")
    fig.text(corner[0].x0, corner[0].y1 + 0.3 * corner[0].height,
             f"Row: the model on y, column: the model on x.\n{NO_PATH_MARK} {models.NO_FORECAST}: no forecast reads "
             f"this state.", color=INK2, va="bottom")
    fig.suptitle("Linear CKA, state by state (diagonal: each model with itself)", x=0.01, ha="left", y=1 - 0.08 / height,
                 va="top", fontsize=10)
    return fig


ROTATION_MARKS = {"procrustes": ("rotation (orthogonal Procrustes)", SLOTS[0], "o"),
                  "ridge": ("linear map (ridge): the linear reference", INK2, "D"),
                  "null": ("rotation fit on shuffled pairs: the null", AXIS, "X")}
# The rows of rotation.png: the centered row first, because its null cosine stays near 0 (on the sphere, a latent with a
# mean far from 0 gives a null cosine above 0). The x label of each score, by normalization: no entry hides the panel.
# On centered latents, the R^2 of the rotation and of the null is about 2 x mean cosine - 1: their predictions have the
# norm 1, and the centered targets a mean near 0. The ridge predictions are shorter. Only the sphere row shows R^2:
# rotation.json keeps the centered R^2 of the 3 maps.
ROWS = ("centered", "sphere")
TOP1_LABEL = "top-1: share of windows mapped\nnearest to their own target"
SCORES = {"cosine": {how: "mean cosine" for how in ROWS}, "top1": {how: TOP1_LABEL for how in ROWS},
          "r2": {"sphere": "R^2 against the variance of the target"}}


def rotation_figure(rotation, seeds):
    """A row for each normalization of ROWS, a column for each score of SCORES, a line for each pair in each direction,
    the rows in the 4 groups of group_rows."""
    fig, axes = plt.subplots(len(ROWS), len(SCORES), figsize=(WIDTH, 0.29 * len(rotation) + 2.4), sharey=True)
    for row, how in enumerate(ROWS):
        fits, bounds = group_rows([f for f in rotation if f["normalization"] == how],
                                  lambda f: (f["source"], f["target"]))
        y = np.arange(len(fits))
        for col, (score_name, xlabels) in enumerate(SCORES.items()):
            ax = axes[row, col]
            if how not in xlabels:
                ax.set_visible(False)
                continue
            for i, (fit_name, (label, color, marker)) in enumerate(ROTATION_MARKS.items()):
                x = [f[fit_name][score_name] for f in fits]
                err = [f[fit_name][f"{score_name}_std"] for f in fits]
                ax.errorbar(x, y + (i - 1) * 0.22, xerr=err, ls="", marker=marker, ms=5, color=color, ecolor=color,
                            label=label)
            for bound in bounds:
                ax.axhline(bound - 0.5, color=AXIS, lw=0.8)
            ax.grid(True, axis="x")
            ax.set_xlabel(xlabels[how])
            ax.set_yticks(y, [f"{f['source']} -> {f['target']}" for f in fits])
        title = "each latent on the unit sphere" if how == "sphere" else "centered, then the unit sphere"
        axes[row, 0].set_title(f"Normalization: {title}", loc="left")
    axes[0, 0].invert_yaxis()
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(ROTATION_MARKS))
    fig.text(0.01, 0.005, f"Marks: mean over {seeds} splits, error bars: std.", color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.975))
    return fig


# The panels of gift_eval_quality.png: (title, x label, the value of a model, the text of a value). RankMe: its value
# and the width of the latent.
GIFT_EVAL_PANELS = (
    ("GM-MASE, lower is better", "seasonal naive = 1, context 8,192", lambda s, q: s["gm_mase"], "{:.3f}".format),
    ("GM-CRPS, lower is better", "seasonal naive = 1, context 8,192", lambda s, q: s["gm_crps"], "{:.3f}".format),
    ("RankMe of the latent", "effective rank", lambda s, q: q["rankme"], None),
    ("RBF SVM probe of the dataset", "balanced accuracy, held-out series",
     lambda s, q: q["probes"]["dataset"]["probes"]["rbf_svm"]["accuracy"], "{:.2f}".format),
)
# The rows of gift_eval_quality.png in the 2 groups of the GIFT-Eval protocol (gift_eval_scores.json): the 3 cf runs
# score with a trained head on the frozen backbone, the 2 Timestral models with their own quantiles.
GIFT_EVAL_GROUPS = (("trained head", models.MODELS[:3]), ("own quantiles", models.MODELS[3:]))


def gift_eval_figure(scores, quality):
    """One panel for each measure of GIFT_EVAL_PANELS, one dot for each model, the rows in the 2 groups of
    GIFT_EVAL_GROUPS. ``scores``: the context_8192 part of gift_eval_scores.json. The probe has its bootstrap interval.
    The value of each dot goes on its right."""
    n = len(models.MODELS)
    fig, axes = plt.subplots(1, len(GIFT_EVAL_PANELS), figsize=(WIDTH, 3.5), sharey=True)
    for ax, (title, xlabel, value, text) in zip(axes, GIFT_EVAL_PANELS):
        x = np.array([value(scores[name], quality[name]) for name in models.MODELS])
        starts, ends = x, x
        if ax is axes[-1]:
            probes = [quality[name]["probes"]["dataset"]["probes"]["rbf_svm"] for name in models.MODELS]
            starts, ends = np.array([p["low"] for p in probes]), np.array([p["high"] for p in probes])
            ax.errorbar(x, np.arange(n), xerr=[x - starts, ends - x], fmt="none", ecolor=INK2, elinewidth=1,
                        label="error bars: 95 % interval")
        ax.scatter(x, np.arange(n), s=64, c=[MODEL_COLORS[name] for name in models.MODELS], edgecolors="white",
                   linewidths=1.5, zorder=3)
        ax.axhline(len(GIFT_EVAL_GROUPS[0][1]) - 0.5, color=AXIS, lw=0.8)
        span = ends.max() - starts.min()
        for i, name in enumerate(models.MODELS):
            label = text(x[i]) if text else f"{x[i]:.0f} of {quality[name]['width']}"
            ax.text(ends[i] + 0.06 * span, i, label, va="center", color=INK2)
        ax.set_xlim(starts.min() - 0.12 * span, ends.max() + 0.5 * span)
        ax.set(title=title, xlabel=xlabel, yticks=np.arange(n))
        ax.grid(True, axis="x")
    axes[0].set_yticklabels(models.MODELS)
    axes[0].invert_yaxis()   # the axes share y: one inversion
    fig.legend(loc="upper right")
    fig.tight_layout(rect=(0.035, 0, 1, 0.93))
    first = 0
    for name, group in GIFT_EVAL_GROUPS:   # the name of a group, rotated at the left of its rows
        middle = fig.transFigure.inverted().transform(axes[0].transData.transform((0, first + (len(group) - 1) / 2)))
        fig.text(0.012, middle[1], name, rotation=90, ha="left", va="center", color=INK2)
        first += len(group)
    return fig


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--latents", required=True, help="the folder of extract.py")
    p.add_argument("--results", required=True, help="the folder of analyse.py")
    p.add_argument("--out", required=True, help="the folder of the figures")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    style()
    out, results = Path(args.out), Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    data = analyse.load(Path(args.latents))
    latent = {name: data.latent(name) for name in models.MODELS}
    projections = {name: pca(z) for name, z in latent.items()}
    save(pca_figure(projections, data.labels), out / "pca_dataset.png")
    for column in analyse.VIEWS:
        path = out / f"views_{column.replace('_bin', '')}.png"
        fig = view_figure(projections, latent, data.labels, column)
        if fig is None:
            print(f"{path.name}: fewer than 2 classes, no figure", flush=True)
        else:
            save(fig, path)
    read = lambda name: json.loads((results / f"{name}.json").read_text())
    quality, similarity = read("quality"), read("similarity")
    save(spectrum_figure(quality), out / "spectrum.png")
    save(probes_figure(quality, read("held_out_seeds")), out / "probes.png")
    save(similarity_figure(similarity), out / "similarity.png")
    save(cka_maps_figure(similarity), out / "cka_maps.png")
    seeds = read("meta")["analysis"]["parts"]["rotation"]["seeds"]
    save(rotation_figure(read("rotation"), seeds), out / "rotation.png")
    if (results / "gift_eval_scores.json").is_file():   # an input of the report, not a part of analyse.py
        save(gift_eval_figure(read("gift_eval_scores")["context_8192"], quality), out / "gift_eval_quality.png")
    else:
        print(f"{results}: no gift_eval_scores.json, no gift_eval_quality.png", flush=True)
    print(f"figures -> {out}", flush=True)


if __name__ == "__main__":
    main()
