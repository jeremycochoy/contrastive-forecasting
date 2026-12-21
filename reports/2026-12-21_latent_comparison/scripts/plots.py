"""The figures of issue #525, from the latents of extract.py and the results of analyse.py.

    python3 plots.py --latents <folder> --results <folder> --out <plots folder>

- views_<label>.png, for the labels of analyse.VIEWS (domain, frequency, term, observed): the latent of each model in
  3 panels, all the classes together with one color and one marker for each class (the request of the user,
  2026-12-21). PCA, PC1 against PC2 and PC3 against PC4. Then LDA (latent_metrics.lda_view): fit on half of the series,
  drawn on the windows of the other half.
- pca_dataset.png: the PCA of each latent for the 28 datasets, in small multiples. Each row of panels shows at most 3
  datasets in color over all the windows in gray.
- spectrum.png: the eigenvalues of the covariance of each latent, and RankMe after each layer.
- probes.png: the balanced accuracy of the probes on held-out series, with the bootstrap interval. The domain probes on
  held-out datasets: the mean and the standard deviation over random splits of the datasets, next to the mean of the
  same probes on the frequency alone (held_out_seeds.json).
- similarity.png: linear CKA with its interval, and the mutual kNN alignment with its chance level.
- cka_maps.png: the layer x layer CKA maps.
- rotation.png: the mean cosine, the top-1 retrieval and R^2 of the rotation fit and of its 2 references.
- gift_eval_quality.png: the GIFT-Eval scores of each model at a context of 8,192 values (gift_eval_scores.json), next
  to RankMe and the RBF SVM probe of the dataset.

save writes each figure as a PNG with a palette of 256 colors. The views, pca_dataset.png, probes.png, rotation.png and
gift_eval_quality.png are WIDTH wide: each text is MIN_TEXT_PX high or more when a GitHub page shows them PAGE_PX wide.
"""
import argparse
import io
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
    fig.suptitle(f"PCA of each latent, colored by dataset (gray: the other windows, axes: the {LIMITS[0]:g} to "
                 f"{LIMITS[1]:g} percentiles)", x=0.01, y=1 - 0.06 / height, ha="left", va="top", fontsize=10)
    return fig


VIEW_TITLES = {"domain": "domain", "frequency": "frequency (the 10 frequencies in 7 groups)",
               "term": "term (the 21 datasets with 3 terms)", "observed_bin": "the observed values of the window"}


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
    """The LDA view (latent_metrics.lda_view). With 2 classes, LDA gives 1 discriminant: y is then a random jitter.
    Returns the count of the held-out windows."""
    test, points, accuracy = LM.lda_view(z, values, groups)
    second = "LD2"
    if points.shape[1] == 1:
        points, second = np.column_stack([points[:, 0], np.random.default_rng(0).uniform(-1, 1, len(test))]), "jitter"
    class_scatter(ax, points, values[test], *view)
    ax.set(xlabel="LD1", ylabel=second)
    ax.set_title(f"LDA: balanced accuracy {accuracy:.0%}")
    return len(test)


def view_figure(projections, states, labels, column):
    """The latent of each model (a column): PCA, PC1 against PC2 and PC3 against PC4, then LDA. None for a label
    with fewer than 2 classes."""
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
        held_out = lda_panel(axes[2, col], states[name][rows, -1], values, groups, view)
    classes, colors, markers = view
    handles = [Line2D([], [], ls="", marker=m, ms=7, color=c) for c, m in zip(colors, markers)]
    fig.legend(handles, [f"{c} ({int((values == c).sum()):,})" for c in classes], loc="outside lower center",
               ncol=min(len(classes), 4))
    fig.suptitle(f"The latent of each model by {VIEW_TITLES[column]}, {int(rows.sum()):,} windows\n"
                 f"PCA axes: the {LIMITS[0]:g} to {LIMITS[1]:g} percentiles. LDA: fit on half of the series, drawn on "
                 f"the {held_out:,} windows of the other half (chance {1 / len(classes):.0%}).", fontsize=10)
    return fig


def spectrum_figure(quality):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    for name in models.MODELS:
        q, color = quality[name], MODEL_COLORS[name]
        eig = np.array(q["spectrum"])
        left.plot(np.arange(1, len(eig) + 1), eig / eig.sum(), color=color, lw=2,
                  label=f"{name} (RankMe {q['rankme']:.1f} of {q['width']})")
        right.plot(np.arange(1, len(q["rankme_layers"]) + 1), q["rankme_layers"], color=color, lw=2, marker="o", ms=5,
                   label=name)
    left.set(yscale="log", xlabel="eigenvalue index", ylabel="share of the variance",
             title="Eigenvalues of the covariance of each latent")
    right.set(xlabel="state (1 = after the first layer, last = h or out_norm)", ylabel="RankMe",
              title="RankMe of each state")
    for ax in (left, right):
        ax.grid(True, axis="y")
        ax.legend()
    fig.tight_layout()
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
    """The 5 probes of a label, the bootstrap interval as error bars. The classes that the probe leaves out go on a
    second line of the title."""
    rows = {name: [quality[name]["probes"][label]["probes"][p] for p in PROBE_NAMES] for name in models.MODELS}
    info = quality[models.MODELS[0]]["probes"][label]
    probe_bars(ax, {name: [r["accuracy"] for r in rs] for name, rs in rows.items()},
               {name: np.array([[r["accuracy"] - r["low"], r["high"] - r["accuracy"]] for r in rs]).T
                for name, rs in rows.items()}, info["chance"])
    dropped = f"\nleft out: {', '.join(info['dropped'])}" if info["dropped"] else ""
    ax.set_title(f"{label}: {info['classes']} classes, {info['windows']:,} held-out windows{dropped}", loc="left")


BASELINE_LABEL = "the same probe on the frequency alone"


def baseline_marks(ax, accuracy):
    """A black mark across the bars of each probe at the accuracy of that probe on the frequency alone."""
    y = np.arange(len(PROBE_NAMES))
    ax.vlines(accuracy, y - 0.45, y + 0.45, color=INK, lw=2.5, label=BASELINE_LABEL, zorder=3)


def span(values):
    """The text of the smallest and the largest of the values, or of their one value."""
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def seeds_panel(ax, seeds):
    """The domain probes on held-out datasets over the kept splits of held_out_seeds.json: the mean of each model, the
    standard deviation as error bars, and the mean of the frequency alone (baseline_marks). The classes that some
    splits leave out go on a second line of the title."""
    summary, splits = seeds["summary"], [seeds["fits"][analyse.FREQUENCY][s] for s in seeds["kept_seeds"]]
    statistic = lambda key: {name: [summary[name][p][key] for p in PROBE_NAMES] for name in models.MODELS}
    probe_bars(ax, statistic("accuracy"), statistic("accuracy_std"), np.mean([s["chance"] for s in splits]))
    baseline_marks(ax, [summary[analyse.FREQUENCY][p]["accuracy"] for p in PROBE_NAMES])
    dropped = sorted(set().union(*(s["dropped"] for s in splits)))
    ax.set_title(f"{analyse.HELD_OUT}: {span([s['classes'] for s in splits])} classes,\n{len(splits)} splits, "
                 f"{span([s['windows'] for s in splits])} held-out windows"
                 + (f"\nleft out on some splits: {', '.join(dropped)}" if dropped else ""), loc="left")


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
    note = ["Each probe fits the windows of half of the series and predicts the windows of the other half. C of the "
            "logistic regression and of the SVMs: a search\nby series on the fit half. Term: the 21 datasets with 3 "
            "terms. Dashed line: chance. Error bars: the 95 % interval of a bootstrap of the held-out series."]
    if analyse.HELD_OUT in panels:
        note.append(f"Domain, held-out datasets: each split holds out half of the datasets of each domain, rounded "
                    f"down. Bars: the mean over the {len(seeds['kept_seeds'])} splits, error bars: the standard "
                    "deviation.\nBlack mark: the mean of the same probe on the one-hot code of the 10 frequencies, no "
                    "latent, on the same splits, with the same C search.")
    fig.text(0.01, 0.005, "\n".join(note), color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    handles, names = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, lw=1.5, ls=(0, (6, 4))))
    names.append("chance")
    if analyse.HELD_OUT in panels:
        handles.append(Line2D([], [], ls="", marker="|", ms=14, mew=2.5, color=INK))
        names.append(BASELINE_LABEL)
    free = axes.flat[PROBE_PANELS.index(None)].get_position()   # the free place, after the layout
    fig.legend(handles, names, loc="center", bbox_to_anchor=(free.x0 + free.width / 2, free.y0 + free.height / 2))
    return fig


def similarity_figure(similarity):
    pairs = similarity["pairs"]
    names = [f"{p['a']}\nand {p['b']}" for p in pairs]
    y = np.arange(len(pairs))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 0.62 * len(pairs) + 1.4), sharey=True)
    cka = np.array([p["cka"] for p in pairs])
    errors = np.array([[p["cka"] - p["cka_low"], p["cka_high"] - p["cka"]] for p in pairs]).T
    left.barh(y, cka, 0.45, xerr=errors, color=SLOTS[0], ecolor=INK, error_kw={"lw": 1})
    knn = np.array([p["mutual_knn"] for p in pairs])
    right.barh(y, knn, 0.45, color=SLOTS[0])
    chance = pairs[0]["mutual_knn_chance"]
    right.axvline(chance, color=INK2, lw=1.5, ls=(0, (6, 4)))
    right.text(chance, 0.5, f" chance {chance:.3f}", fontsize=7.5, color=INK2, va="center")   # between 2 bars
    for ax, values, ends in ((left, cka, cka + errors[1]), (right, knn, knn)):
        for yy, v, end in zip(y, values, ends):
            ax.text(end + 0.015, yy, f"{v:.3f}", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, 1.12)
        ax.grid(True, axis="x")
    left.set(yticks=y, yticklabels=names, xlabel="linear CKA (95 % bootstrap interval over the series)",
             title="Linear CKA of the latents")
    right.set(xlabel="share of the 10 nearest windows of other series that both latents give",
              title="Mutual kNN alignment")
    left.invert_yaxis()
    fig.tight_layout()
    return fig


def cka_maps_figure(similarity):
    maps = {(m["a"], m["b"]): np.array(m["cka"]) for m in similarity["maps"]}
    short = {name: [n.replace("layer ", "").replace("block ", "") for n in layers]
             for name, layers in similarity["layers"].items()}
    panels = [(a, a) for a in models.MODELS] + analyse.PAIRS
    columns = len(models.MODELS)
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.8 * columns, 3.5 * rows), layout="constrained", squeeze=False)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    for ax, (a, b) in zip(axes.flat, panels):
        image = ax.imshow(maps[(a, b)], cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        ax.set_xticks(range(len(short[b])), short[b], fontsize=7.5, rotation=45, ha="right")
        ax.set_yticks(range(len(short[a])), short[a], fontsize=7.5)
        ax.set(xlabel=b, ylabel=a)
        ax.spines[["top", "right"]].set_visible(True)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.6, label="linear CKA")
    fig.suptitle("Linear CKA of each pair of states (numbers: the layers, then h or out_norm). Row 1: each model with "
                 "itself", x=0.02, ha="left", fontsize=10)
    return fig


ROTATION_MARKS = {"procrustes": ("rotation (orthogonal Procrustes)", SLOTS[0], "o"),
                  "ridge": ("linear map (ridge): the linear reference", INK2, "D"),
                  "null": ("rotation fit on shuffled pairs: the null", AXIS, "X")}
# The scores of rotation.png in their order, with the x label of each normalization. On centered latents, the targets
# have a mean near 0: R^2 is then 2 x mean cosine - 1, and the null of R^2 is -1.
SCORES = {"cosine": ("mean cosine",) * 2, "top1": ("top-1 retrieval accuracy",) * 2,
          "r2": ("R^2 against the variance of the target", "R^2 = 2 × mean cosine - 1 (null -1)")}


def rotation_figure(rotation, seeds):
    """A row for each normalization, a column for each score of SCORES, a line for each pair in each direction."""
    fig, axes = plt.subplots(2, len(SCORES), figsize=(WIDTH, 0.29 * len(rotation) + 2.4), sharey=True)
    for row, how in enumerate(("sphere", "centered")):
        fits = [f for f in rotation if f["normalization"] == how]
        y = np.arange(len(fits))
        for col, (score_name, xlabels) in enumerate(SCORES.items()):
            ax = axes[row, col]
            for i, (fit_name, (label, color, marker)) in enumerate(ROTATION_MARKS.items()):
                x = [f[fit_name][score_name] for f in fits]
                err = [f[fit_name][f"{score_name}_std"] for f in fits]
                ax.errorbar(x, y + (i - 1) * 0.22, xerr=err, ls="", marker=marker, ms=5, color=color, ecolor=color,
                            label=label)
            ax.grid(True, axis="x")
            ax.set_xlabel(xlabels[row])
            ax.set_yticks(y, [f"{f['source']} -> {f['target']}" for f in fits])
        title = "each latent on the unit sphere" if how == "sphere" else "centered, then the unit sphere"
        axes[row, 0].set_title(f"Normalization: {title}", loc="left")
    axes[0, 0].invert_yaxis()
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(ROTATION_MARKS))
    fig.text(0.01, 0.005, f"The held-out 20 % of the series. Marks: the mean over {seeds} splits, error bars: the "
             "standard deviation. A latent of width 192 gets 64 columns of zeros against a\nlatent of width 256. On "
             "the unit sphere, R^2 also depends on the mean of the target.", color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))
    return fig


# The panels of gift_eval_quality.png: (title, x label, the value of a model, the text of a value). RankMe: its value
# and the width of the latent.
GIFT_EVAL_PANELS = (
    ("GM-MASE, lower is better", "seasonal naive = 1", lambda s, q: s["gm_mase"], "{:.3f}".format),
    ("GM-CRPS, lower is better", "seasonal naive = 1", lambda s, q: s["gm_crps"], "{:.3f}".format),
    ("RankMe of the latent", "effective rank", lambda s, q: q["rankme"], None),
    ("RBF SVM probe of the dataset", "balanced accuracy, held-out series",
     lambda s, q: q["probes"]["dataset"]["probes"]["rbf_svm"]["accuracy"], "{:.2f}".format),
)


def gift_eval_figure(scores, quality):
    """One panel for each measure of GIFT_EVAL_PANELS, one dot for each model. ``scores``: the context_8192 part of
    gift_eval_scores.json. The probe has its bootstrap interval. The value of each dot goes on its right."""
    n = len(models.MODELS)
    fig, axes = plt.subplots(1, len(GIFT_EVAL_PANELS), figsize=(WIDTH, 3.5), sharey=True)
    for ax, (title, xlabel, value, text) in zip(axes, GIFT_EVAL_PANELS):
        x = np.array([value(scores[name], quality[name]) for name in models.MODELS])
        starts, ends = x, x
        if ax is axes[-1]:
            probes = [quality[name]["probes"]["dataset"]["probes"]["rbf_svm"] for name in models.MODELS]
            starts, ends = np.array([p["low"] for p in probes]), np.array([p["high"] for p in probes])
            ax.errorbar(x, np.arange(n), xerr=[x - starts, ends - x], fmt="none", ecolor=INK2, elinewidth=1)
        ax.scatter(x, np.arange(n), s=64, c=[MODEL_COLORS[name] for name in models.MODELS], edgecolors="white",
                   linewidths=1.5, zorder=3)
        span = ends.max() - starts.min()
        for i, name in enumerate(models.MODELS):
            label = text(x[i]) if text else f"{x[i]:.0f} of {quality[name]['width']}"
            ax.text(ends[i] + 0.06 * span, i, label, va="center", color=INK2)
        ax.set_xlim(starts.min() - 0.12 * span, ends.max() + 0.5 * span)
        ax.set(title=title, xlabel=xlabel, yticks=np.arange(n))
        ax.grid(True, axis="x")
    axes[0].set_yticklabels(models.MODELS)
    axes[0].invert_yaxis()   # the axes share y: one inversion
    fig.text(0.01, 0.01, "GIFT-Eval: 97 configurations, context 8,192 values. Our 4 runs at step 80k, and the "
             "published weights of Timestral-5M.\nL_align, L_align + L_rep and L_align + L_rep 8+8: a trained head on "
             "the frozen latent. The 2 Timestral models: the quantiles of the model itself.\nRankMe and the probe: the "
             "latents of this report. Error bars: the 95 % bootstrap interval.", color=INK2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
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
    labels, states = analyse.load(Path(args.latents))
    projections = {name: pca(states[name][:, -1]) for name in models.MODELS}
    save(pca_figure(projections, labels), out / "pca_dataset.png")
    for column in analyse.VIEWS:
        fig, path = view_figure(projections, states, labels, column), out / f"views_{column.replace('_bin', '')}.png"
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
