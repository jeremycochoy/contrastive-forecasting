"""The figures of issue #525, from the latents of extract.py and the results of analyse.py.

    python3 plots.py --latents <folder> --results <folder> --out <plots folder>

- views_<label>.png, for the labels of analyse.VIEWS (domain, frequency, term, observed): the latent of each model in
  3 panels, all the classes together with one color and one marker for each class (the request of the user,
  2026-12-21). PCA, PC1 against PC2 and PC3 against PC4. Then LDA (latent_metrics.lda_view): fit on half of the series,
  drawn on the windows of the other half.
- pca_dataset.png: the PCA of each latent for the 28 datasets, in small multiples. Each row of panels shows at most 3
  datasets in color over all the windows in gray.
- spectrum.png: the eigenvalues of the covariance of each latent, and RankMe after each layer.
- probes.png: the balanced accuracy of the probes on held-out series, and of the domain probes on held-out datasets.
- similarity.png: linear CKA with its interval, and the mutual kNN alignment with its chance level.
- cka_maps.png: the layer x layer CKA maps.
- rotation.png: the scores of the rotation fit and of its 2 references.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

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
PANEL = 1.95               # the side of a panel of the dataset figure, in inches
PAIRS = ((0, 1), (2, 3))   # the PCA panels: PC1 against PC2, PC3 against PC4
LIMITS = (0.5, 99.5)       # the PCA axes show these percentiles of the windows
DPI = 110


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 9, "axes.titlecolor": INK, "legend.frameon": False, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False})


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


def pca_panel(ax, scores, pair, mask, colors, classes, values):
    """All the windows in gray, then the windows of each class in its color, the largest class first."""
    ax.scatter(scores[:, pair[0]], scores[:, pair[1]], s=1.2, c=GRAY, linewidths=0, rasterized=True)
    for name, color in sorted(zip(classes, colors), key=lambda item: -(mask & (values == item[0])).sum()):
        rows = mask & (values == name)
        ax.scatter(scores[rows, pair[0]], scores[rows, pair[1]], s=3, c=color, alpha=0.8, linewidths=0,
                   rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(True)


def pca_figure(projections, labels, path):
    """The datasets: a row for each group of 3 datasets or fewer, a column for each model and PC pair."""
    every = np.ones(len(labels), dtype=bool)
    rows = [(domain, group, SLOTS[:3], every) for domain, group in dataset_rows(labels)]
    values, columns = labels["dataset"].to_numpy(), len(models.MODELS) * len(PAIRS)
    width, height = PANEL * columns + 2.5, PANEL * len(rows) + 1.0
    fig, axes = plt.subplots(len(rows), columns, figsize=(width, height), squeeze=False)
    for col, (name, pair) in enumerate((m, p) for m in models.MODELS for p in PAIRS):
        scores, shares = projections[name]
        axes[0, col].set_title(f"{name}\nx PC{pair[0] + 1} ({shares[pair[0]]:.0%}), y PC{pair[1] + 1} "
                               f"({shares[pair[1]]:.0%})", fontsize=8)
        for row, (row_name, classes, colors, mask) in enumerate(rows):
            ax = axes[row, col]
            pca_panel(ax, scores, pair, mask, colors, classes, values)
            ax.set_xlim(limits(scores[:, pair[0]])), ax.set_ylim(limits(scores[:, pair[1]]))
            if col == 0:
                ax.set_ylabel(row_name)
    for row, (_, classes, colors, mask) in enumerate(rows):
        handles = [Line2D([], [], ls="", marker="o", ms=6, color=c) for c in colors[:len(classes)]]
        names = [f"{c} ({int((mask & (values == c)).sum())})" for c in classes]
        axes[row, -1].legend(handles, names, loc="center left", bbox_to_anchor=(1.03, 0.5), handletextpad=0.2)
    fig.suptitle(f"PCA of each latent, colored by dataset (gray: the other windows, axes: the {LIMITS[0]:g} to "
                 f"{LIMITS[1]:g} percentiles)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1 - 2.5 / width, 1 - 0.45 / height))   # room for the legends and the title
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


VIEW_TITLES = {"domain": "domain", "frequency": "frequency (the 10 frequencies in 7 groups)",
               "term": "term (the 21 datasets with 3 terms)", "observed_bin": "the observed values of the window"}


def view_classes(column, values):
    """(classes, colors, markers) of the view of a label: the classes in their order, with the ramp for an order."""
    order = {"frequency": list(dict.fromkeys(analyse.FREQUENCY_GROUPS.values())), "term": score.TERMS,
             "observed_bin": samples.OBSERVED_BINS}.get(column, sorted(set(values)))
    classes = [name for name in order if name in set(values)]
    colors = ORDINAL if column in ("term", "observed_bin") else VIEW_HUES
    return classes, colors[:len(classes)], MARKERS[:len(classes)]


def class_scatter(ax, points, values, classes, colors, markers):
    """One color and one marker for each class, the largest class drawn first."""
    for i in sorted(range(len(classes)), key=lambda i: -(values == classes[i]).sum()):
        rows = values == classes[i]
        ax.scatter(points[rows, 0], points[rows, 1], s=10, c=colors[i], marker=markers[i], alpha=0.6, linewidths=0,
                   rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(True)


def lda_panel(ax, z, values, groups, view):
    """The LDA view (latent_metrics.lda_view). With 2 classes, LDA gives 1 discriminant: y is then a random jitter."""
    test, points, accuracy = LM.lda_view(z, values, groups)
    second = "LD2"
    if points.shape[1] == 1:
        points, second = np.column_stack([points[:, 0], np.random.default_rng(0).uniform(-1, 1, len(test))]), "jitter"
    class_scatter(ax, points, values[test], *view)
    ax.set(xlabel="LD1", ylabel=second)
    ax.set_title(f"LDA fit on half of the series, {len(test):,} windows of the other half\n"
                 f"held-out balanced accuracy {accuracy:.0%} (chance {1 / len(view[0]):.0%})", fontsize=9.5)


def view_figure(projections, states, labels, column, path):
    """The latent of each model (a column): PCA, PC1 against PC2 and PC3 against PC4, then LDA. No figure for a label
    with fewer than 2 classes."""
    rows, values = analyse.view_labels(labels, column)
    view, groups = view_classes(column, values), labels["group"].to_numpy()[rows]
    if len(view[0]) < 2:
        print(f"{path.name}: fewer than 2 classes, no figure", flush=True)
        return
    fig, axes = plt.subplots(3, len(models.MODELS), figsize=(4.3 * len(models.MODELS), 14))
    for col, name in enumerate(models.MODELS):
        scores, shares = projections[name][0][rows], projections[name][1]
        for row, (a, b) in enumerate(PAIRS):
            ax = axes[row, col]
            class_scatter(ax, scores[:, [a, b]], values, *view)
            ax.set_xlim(limits(scores[:, a])), ax.set_ylim(limits(scores[:, b]))
            ax.set(xlabel=f"PC{a + 1} ({shares[a]:.0%} of the variance)", ylabel=f"PC{b + 1} ({shares[b]:.0%})")
        axes[0, col].set_title(f"{name}\nPCA of the latents", fontsize=10.5)
        lda_panel(axes[2, col], states[name][rows, -1], values, groups, view)
    classes, colors, markers = view
    handles = [Line2D([], [], ls="", marker=m, ms=8, color=c) for c, m in zip(colors, markers)]
    fig.legend(handles, [f"{c} ({int((values == c).sum()):,})" for c in classes], loc="lower center",
               ncol=len(classes), fontsize=10)
    fig.suptitle(f"The latent of each model by {VIEW_TITLES[column]}, {int(rows.sum()):,} windows (PCA axes: the "
                 f"{LIMITS[0]:g} to {LIMITS[1]:g} percentiles)", fontsize=12)
    fig.tight_layout(rect=(0, 0.035, 1, 0.98))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def spectrum_figure(quality, path):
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
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


PROBE_NAMES = {"lda": "LDA", "logistic": "logistic regression", "linear_svm": "linear SVM", "rbf_svm": "RBF SVM",
               "knn": "kNN (cosine, k = 10)"}


def probe_panel(ax, quality, label):
    """The 5 probes of a label (rows), one bar for each model, the bootstrap interval, and chance."""
    n = len(models.MODELS)
    height = 0.84 / n
    for i, name in enumerate(models.MODELS):
        rows = [quality[name]["probes"][label]["probes"][p] for p in PROBE_NAMES]
        value = np.array([r["accuracy"] for r in rows])
        interval = np.array([[r["accuracy"] - r["low"], r["high"] - r["accuracy"]] for r in rows]).T
        ax.barh(np.arange(len(rows)) + (i - (n - 1) / 2) * height, value, height * 0.85, xerr=interval,
                color=MODEL_COLORS[name], ecolor=INK2, error_kw={"lw": 1}, label=name)
    info = quality[models.MODELS[0]]["probes"][label]
    ax.axvline(info["chance"], color=INK2, lw=1.5, ls=(0, (6, 4)))
    dropped = f", left out: {', '.join(info['dropped'])}" if info["dropped"] else ""
    ax.set_title(f"{label}: {info['classes']} classes{dropped}, {info['windows']:,} held-out windows", loc="left")
    ax.set_yticks(np.arange(len(PROBE_NAMES)), list(PROBE_NAMES.values()))
    ax.set_xlim(0, 1)
    ax.grid(True, axis="x")


# The panels of probes.png, row by row: the domain probe on held-out datasets goes below the domain probe by series.
PROBE_PANELS = ("dataset", "frequency", "term", "domain", None, analyse.HELD_OUT)


def probes_figure(quality, path):
    shown = lambda label: label and "skipped" not in quality[models.MODELS[0]]["probes"][label]
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 15), sharex=True, sharey=True)
    for ax, label in zip(axes.flat, PROBE_PANELS):
        if shown(label):
            probe_panel(ax, quality, label)
        else:
            ax.set_visible(False)
    for column in axes.T:   # the lowest panel of each column shows the x axis
        for lowest in [ax for ax in column if ax.get_visible()][-1:]:
            lowest.xaxis.set_tick_params(labelbottom=True)
            lowest.set_xlabel("balanced accuracy on the windows of held-out series or datasets")
    for row in axes:   # the first panel of each row shows the names of the probes
        for first in [ax for ax in row if ax.get_visible()][:1]:
            first.yaxis.set_tick_params(labelleft=True)
    axes[0, 0].invert_yaxis()   # the axes share y: one inversion
    axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.01, 0.01, "Each probe fits the windows of half of the series and predicts the windows of the other "
             "half. Domain, held-out datasets: half of the datasets. C of the logistic regression and of the SVMs: a "
             "search by series on the fit half. Error bars: the 95 % interval of a bootstrap of the held-out series or "
             "datasets. Dashed line: chance. Term: the 21 datasets with 3 terms.", fontsize=7.5, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def similarity_figure(similarity, path):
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
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def cka_maps_figure(similarity, path):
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
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


ROTATION_MARKS = {"procrustes": ("rotation (orthogonal Procrustes)", SLOTS[0], "o"),
                  "ridge": ("linear map (ridge): the linear reference", INK2, "D"),
                  "null": ("rotation fit on shuffled pairs: the null", AXIS, "X")}
SCORES = {"r2": "R^2 against the variance of the target", "cosine": "mean cosine", "top1": "top-1 retrieval accuracy"}


def rotation_figure(rotation, seeds, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 0.36 * len(rotation) + 2.2), sharey=True)
    for row, how in enumerate(("sphere", "centered")):
        fits = [f for f in rotation if f["normalization"] == how]
        y = np.arange(len(fits))
        for col, (score_name, xlabel) in enumerate(SCORES.items()):
            ax = axes[row, col]
            for i, (fit_name, (label, color, marker)) in enumerate(ROTATION_MARKS.items()):
                x = [f[fit_name][score_name] for f in fits]
                err = [f[fit_name][f"{score_name}_std"] for f in fits]
                ax.errorbar(x, y + (i - 1) * 0.22, xerr=err, ls="", marker=marker, ms=6, color=color, ecolor=color,
                            label=label)
            if score_name == "r2":
                ax.axvline(0, color=AXIS, lw=1)
            ax.grid(True, axis="x")
            ax.set_xlabel(xlabel)
            ax.set_yticks(y, [f"{f['source']} -> {f['target']}" for f in fits], fontsize=8)
        title = "each latent on the unit sphere" if how == "sphere" else "centered, then the unit sphere"
        axes[row, 0].set_title(f"Normalization: {title}", loc="left")
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.01, 0.005, f"The held-out 20 % of the series. Marks: the mean over {seeds} splits, error bars: the "
             "standard deviation. A latent of width 192 gets 64 columns of zeros against a latent of width 256.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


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
    pca_figure(projections, labels, out / "pca_dataset.png")
    for column in analyse.VIEWS:
        view_figure(projections, states, labels, column, out / f"views_{column.replace('_bin', '')}.png")
    read = lambda name: json.loads((results / f"{name}.json").read_text())
    spectrum_figure(read("quality"), out / "spectrum.png")
    probes_figure(read("quality"), out / "probes.png")
    similarity_figure(read("similarity"), out / "similarity.png")
    cka_maps_figure(read("similarity"), out / "cka_maps.png")
    rotation_figure(read("rotation"), read("meta")["analysis"]["parts"]["rotation"]["seeds"], out / "rotation.png")
    print(f"figures -> {out}", flush=True)


if __name__ == "__main__":
    main()
