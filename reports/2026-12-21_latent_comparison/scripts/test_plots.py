"""The figures of plots.py (issue #525): their marks, their layout and their files. The figures of the results read
the JSON files of results/, or results that the tests make with the names of the states of models.state_names. The
figures of the latents read random latents.

    python3 -m pytest reports/2026-12-21_latent_comparison/scripts
"""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import BarContainer
from matplotlib.colors import to_hex
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import models  # noqa: E402
import plots  # noqa: E402
import samples  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
BASELINE = (0.2, 0.25, 0.3, 0.35)   # the mean accuracies of the frequency on the test splits, probe by probe (no kNN)
STATE_COUNTS = dict(zip(models.MODELS, (7, 7, 9, 10, 10)))   # the states of each model, as extract.py gives them


def result(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


@pytest.fixture(autouse=True)
def style():
    """The style of plots.main, then the style of before."""
    with matplotlib.rc_context():
        plots.style()
        yield


@pytest.fixture(scope="module")
def quality():
    return result("quality")


def held_out_seeds():
    """A held_out_seeds.json with the keys of analyse.held_out_seeds: 4 seeds, seed 2 skipped. Model i gets the mean
    accuracy 0.3 + 0.1 i + 0.01 j on probe j, with the standard deviation 0.01 (i + 1). The frequency gets BASELINE on
    the probes of analyse.FREQUENCY_PROBES."""
    split = lambda windows: {"probes": {}, "chance": 1 / 7, "classes": 7, "dropped": [], "windows": windows}
    fits = [split(5000), split(6000), {"skipped": "fewer than 2 classes stay"}, split(7000)]
    summary = {name: {p: {"accuracy": 0.3 + 0.1 * i + 0.01 * j, "accuracy_std": 0.01 * (i + 1)}
                      for j, p in enumerate(plots.PROBE_NAMES)} for i, name in enumerate(models.MODELS)}
    summary[analyse.FREQUENCY] = {p: {"accuracy": a, "accuracy_std": 0.02}
                                  for p, a in zip(analyse.FREQUENCY_PROBES, BASELINE)}
    return {"label": analyse.HELD_OUT, "seeds": 4, "kept_seeds": [0, 1, 3], "summary": summary,
            "fits": {name: fits for name in summary}}


@pytest.fixture(scope="module")
def latents():
    """(labels, latent, projections): random latents of width 8 of the 5 models on 240 windows, 3 domains of 2
    datasets, 4 series of 10 windows each."""
    rows = [{"domain": domain, "dataset": f"{domain[:3].lower()}_dataset_{k}", "dataset_name": f"{domain}{k}",
             "frequency": "H", "term": "short", "observed_bin": samples.OBSERVED_BINS[s % 3], "group": f"{domain}{k}/{s}"}
            for domain in ("Econ/Fin", "Energy", "Web/CloudOps") for k in range(2) for s in range(4) for _ in range(10)]
    labels, rng = pd.DataFrame(rows), np.random.default_rng(0)
    latent = {name: rng.normal(size=(len(labels), 8)) for name in models.MODELS}
    return labels, latent, {name: plots.pca(z) for name, z in latent.items()}


def layer_results(seed=0):
    """(quality, similarity): the parts of quality.json and similarity.json that spectrum.png and cka_maps.png read, for
    the states of STATE_COUNTS with the names of models.state_names. Random values."""
    rng = np.random.default_rng(seed)
    names = {name: models.state_names(name, count) for name, count in STATE_COUNTS.items()}
    quality = {name: {"width": 192, "rankme": 100.0 + i, "spectrum": sorted(rng.uniform(size=192), reverse=True),
                      "rankme_layers": rng.uniform(50, 200, STATE_COUNTS[name]).tolist(), "layers": names[name][0],
                      "latent": names[name][1]} for i, name in enumerate(models.MODELS)}
    maps = [{"a": a, "b": b, "cka": rng.uniform(size=(STATE_COUNTS[a], STATE_COUNTS[b])).tolist()}
            for a, b in itertools.combinations_with_replacement(models.MODELS, 2)]
    similarity = {"maps": maps, "layers": {name: n[0] for name, n in names.items()},
                  "latent": {name: n[1] for name, n in names.items()}}
    return quality, similarity


def texts(fig):
    """The text of the figure: the titles, the labels, the legends and the notes."""
    return " ".join(t.get_text() for t in fig.findobj(plt.Text))


def test_the_ridge_is_the_linear_reference():
    """Ridge minimizes only the squared error: on cosine and top-1 it can score lower than the rotation
    (tests/test_latent_metrics.py)."""
    label = plots.ROTATION_MARKS["ridge"][0]
    assert "linear reference" in label and "upper" not in label


def test_save_writes_a_png_of_256_colors_or_fewer_and_closes_the_figure(tmp_path):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.scatter(*np.random.default_rng(0).normal(size=(2, 2000)), c=np.arange(2000), alpha=0.5)
    plots.save(fig, tmp_path / "figure.png")
    image = Image.open(tmp_path / "figure.png")
    assert image.mode == "P" and image.size == (3 * plots.DPI, 2 * plots.DPI)
    assert not plt.fignum_exists(fig.number)


def bars(ax):
    """{model: (the widths of its bars [probes], the start and the end of each error bar [probes, 2])} of a panel."""
    return {c.get_label(): (np.array([p.get_width() for p in c.patches]),
                            np.array([s[:, 0] for s in c.errorbar.lines[2][0].get_segments()]))
            for c in ax.containers if isinstance(c, BarContainer)}


def test_the_held_out_domain_panel_shows_the_mean_and_the_spread_over_the_splits(quality):
    """Each bar: the mean over the splits, its error bar: the standard deviation. A black mark for each probe: the mean
    of the frequency on the same splits. The other panels keep the bootstrap intervals."""
    seeds = held_out_seeds()
    fig = plots.probes_figure(quality, seeds)
    panel = lambda title: [ax for ax in fig.axes if ax.get_title(loc="left").startswith(title)][0]
    held_out = bars(panel(analyse.HELD_OUT))
    assert list(held_out) == list(models.MODELS)
    for name, (widths, errors) in held_out.items():
        mean = np.array([seeds["summary"][name][p]["accuracy"] for p in plots.PROBE_NAMES])
        std = np.array([seeds["summary"][name][p]["accuracy_std"] for p in plots.PROBE_NAMES])
        np.testing.assert_allclose(widths, mean)
        np.testing.assert_allclose(errors, np.column_stack([mean - std, mean + std]))
    for name, (_, errors) in bars(panel("dataset (")).items():
        probes = [quality[name]["probes"]["dataset"]["probes"][p] for p in plots.PROBE_NAMES]
        np.testing.assert_allclose(errors, [(p["low"], p["high"]) for p in probes])
    marks = [c for ax in fig.axes for c in ax.collections if c.get_label() == plots.BASELINE_LABEL]
    assert len(marks) == 1 and isinstance(marks[0], LineCollection) and marks[0] in panel(analyse.HELD_OUT).collections
    segments = sorted(marks[0].get_segments(), key=lambda s: s[:, 1].mean())   # y: the probes in their order
    assert [s[0, 0] for s in segments] == list(BASELINE) and all(s[0, 0] == s[1, 0] for s in segments)
    rows = [list(plots.PROBE_NAMES).index(p) for p in analyse.FREQUENCY_PROBES]   # no mark on the kNN row
    assert [s[:, 1].mean() for s in segments] == pytest.approx(rows)
    assert "neighbours" not in texts(fig)   # the reason of the missing kNN mark is in the companion file, not in a note
    legend = [t.get_text() for leg in fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
              for t in leg.get_texts()]
    assert plots.BASELINE_LABEL in legend and set(models.MODELS) <= set(legend)
    assert panel(analyse.HELD_OUT).get_title(loc="left") == f"{analyse.HELD_OUT}: mean ± std over 3 splits"
    info = quality[models.MODELS[0]]["probes"]["dataset"]
    assert panel("dataset (").get_title(loc="left") == f"dataset ({info['classes']} classes), error bars: 95 % interval"
    assert "held-out windows" not in texts(fig)   # the counts are in the companion file, not in a note
    plt.close(fig)


def test_the_probes_figure_hides_the_held_out_domain_panel_with_no_split_kept(quality):
    """run.sh --smoke: one dataset for each domain, thus no split keeps 2 classes."""
    seeds = {**held_out_seeds(), "kept_seeds": [], "summary": {}}
    fig = plots.probes_figure(quality, seeds)
    assert not [ax for ax in fig.axes if ax.get_visible() and ax.get_title(loc="left").startswith(analyse.HELD_OUT)]
    assert plots.BASELINE_LABEL not in texts(fig) and "splits" not in texts(fig)
    plt.close(fig)


def test_the_titles_of_the_probes_figure_do_not_overlap(quality):
    """The 5 panel titles stay inside the figure."""
    fig = plots.probes_figure(quality, held_out_seeds())
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.title.get_window_extent(renderer) if ax.get_title() else ax._left_title.get_window_extent(renderer)
             for ax in fig.axes if ax.get_visible() and (ax.get_title() or ax.get_title(loc="left"))]
    assert len(boxes) == 5
    assert not any(a.overlaps(b) for a, b in itertools.combinations(boxes, 2))
    assert all(fig.bbox.x0 <= box.x0 and box.x1 <= fig.bbox.x1 for box in boxes)
    plt.close(fig)


def test_the_rotation_figure_gives_the_centered_row_first_in_4_groups():
    """The centered row first: its null cosine stays near 0. Its R^2 panel is hidden: on centered latents, the R^2 of
    the rotation and of the null is about 2 × mean cosine - 1. rotation.json keeps the R^2 of the ridge. The rows go in
    the 4 groups of plots.pair_group."""
    fig = plots.rotation_figure(result("rotation"), 5)
    rows = np.array(fig.axes).reshape(2, 3)
    assert "centered" in rows[0, 0].get_title(loc="left") and "sphere" in rows[1, 0].get_title(loc="left")
    assert not rows[0, 2].get_visible()
    assert [ax.get_xlabel().split()[0] for ax in rows[1]] == ["mean", "top-1:", "R^2"]
    assert rows[0, 1].get_xlabel() == plots.TOP1_LABEL
    pairs = [t.get_text().split(" -> ") for t in rows[0, 0].get_yticklabels()]
    groups = [plots.pair_group(a, b) for a, b in pairs]
    assert groups == sorted(groups) and [groups.count(g) for g in range(4)] == [6, 6, 6, 2]
    legend = [t.get_text() for leg in fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
              for t in leg.get_texts()]
    assert legend == [label for label, _, _ in plots.ROTATION_MARKS.values()]
    plt.close(fig)


def test_the_gift_eval_figure_gives_one_panel_for_each_measure_in_the_model_order(quality):
    scores = result("gift_eval_scores")["context_8192"]
    fig = plots.gift_eval_figure(scores, quality)
    probe = lambda name: quality[name]["probes"]["dataset"]["probes"]["rbf_svm"]["accuracy"]
    measures = [[scores[name]["gm_mase"] for name in models.MODELS], [scores[name]["gm_crps"] for name in models.MODELS],
                [quality[name]["rankme"] for name in models.MODELS], [probe(name) for name in models.MODELS]]
    assert len(fig.axes) == len(measures)
    for ax, values in zip(fig.axes, measures):
        points, = [c for c in ax.collections if isinstance(c, PathCollection)]
        np.testing.assert_allclose(points.get_offsets()[:, 0], values)
        assert [to_hex(c) for c in points.get_facecolors()] == [plots.MODEL_COLORS[name] for name in models.MODELS]
        assert ax.yaxis_inverted()   # the first model on top, as in the other figures
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == list(models.MODELS)
    assert "trained head" in texts(fig) and "own quantiles" in texts(fig)   # the 2 groups of GIFT_EVAL_GROUPS
    assert "context 8,192" in fig.axes[0].get_xlabel()
    assert [t.get_text() for leg in fig.legends for t in leg.get_texts()] == ["error bars: 95 % interval"]
    plt.close(fig)


def test_the_spectrum_marks_the_latent_and_the_states_with_no_forecast_path():
    """RankMe after each state in 2 panels on one y scale: the 3 L_align models, then the 2 Timestral models. Each state
    at the tick of its name: the latent of the 6-layer models goes with the latent of the 8-layer model, with no point
    at layer 7 or layer 8. A large mark on the latent, a hollow mark on each state that feeds no forecast."""
    layer_quality, _ = layer_results()
    fig = plots.spectrum_figure(layer_quality)
    align, timestral = fig.axes[1], fig.axes[2]
    marks = lambda ax, gid: {c.get_label(): c.get_offsets()[:, 0].tolist()
                             for c in ax.collections if c.get_gid() == gid}
    assert marks(align, "latent") == {name: [9] for name in models.MODELS[:3]}
    assert marks(timestral, "latent") == {name: [8] for name in models.MODELS[3:]}
    assert marks(align, "no forecast path") == {}
    assert marks(timestral, "no forecast path") == {name: [9, 10] for name in models.MODELS[3:]}
    lines = {line.get_label(): line for ax in (align, timestral) for line in ax.lines
             if line.get_label() in models.MODELS}
    assert {name: line.get_ydata().tolist() for name, line in lines.items()} == \
        {name: q["rankme_layers"] for name, q in layer_quality.items()}
    assert lines[models.MODELS[0]].get_xdata().tolist() == [1, 2, 3, 4, 5, 6, 9]   # no layer 7 or 8: a 6-layer model
    assert [t.get_text() for t in align.get_xticklabels()] == [str(i) for i in range(1, 9)] + ["latent"]
    assert [t.get_text() for t in timestral.get_xticklabels()] == \
        [str(i) for i in range(1, 8)] + ["latent", f"8{plots.NO_PATH_MARK}", f"out_norm{plots.NO_PATH_MARK}"]
    assert align.get_ylim() == timestral.get_ylim()
    assert "Diamond: the latent" in texts(fig) and models.NO_FORECAST in texts(fig)
    plt.close(fig)


def test_the_cka_maps_give_each_pair_once_and_label_the_latent_and_the_states_with_no_forecast_path():
    """The upper triangle of a grid of the 5 models: the row gives the model on y, the column the model on x. Each
    model with itself on the diagonal. The names of the states go on the top edge and on the right edge."""
    _, layer_similarity = layer_results()
    fig = plots.cka_maps_figure(layer_similarity)
    assert sum(1 for ax in fig.axes if ax.images and ax.get_visible()) == 15
    grid = np.array(fig.axes[:25]).reshape(5, 5)   # the axes of plt.subplots, row by row
    maps = {(m["a"], m["b"]): np.array(m["cka"]) for m in layer_similarity["maps"]}
    for i, j in itertools.product(range(5), range(5)):
        ax = grid[i, j]
        assert ax.get_visible() == (j >= i)
        if j >= i:
            np.testing.assert_array_equal(ax.images[0].get_array(), maps[(models.MODELS[i], models.MODELS[j])])
    expected = [str(i) for i in range(1, 8)] + ["latent", f"8{plots.NO_PATH_MARK}", f"out_norm{plots.NO_PATH_MARK}"]
    assert [t.get_text() for t in grid[3, 4].get_yticklabels()] == expected   # the row of Timestral, our run
    assert [t.get_text() for t in grid[0, 3].get_xticklabels()] == expected   # its column
    assert [t.get_text() for t in grid[0, 0].get_xticklabels()] == [str(i) for i in range(1, 7)] + ["latent"]
    assert [ax.get_title() for ax in grid[0]] == list(models.MODELS)
    assert [ax.get_ylabel() for ax in grid[:, 4]] == list(models.MODELS) and models.NO_FORECAST in texts(fig)
    fig.canvas.draw()   # the labels of the states show only on the top row and on the right column
    shown = lambda ax: [t for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_visible() and t.get_text()]
    assert all(bool(shown(grid[i, j])) == (i == 0 or j == 4) for i, j in itertools.product(range(5), range(5))
               if j >= i)
    plt.close(fig)


def test_the_lda_view_names_the_classes_that_it_drops(latents):
    """The class Solo has one series: one half of the split misses it. The LDA panel drops it and says so. With one
    other class only, the panel says that fewer than 2 classes stay."""
    labels, latent, projections = latents
    solo = labels["group"] == "Energy0/0"
    for others, end in ((labels["domain"], "(dropped: Solo)"), ("Rest", "fewer than 2 classes\non both halves")):
        fig = plots.view_figure(projections, latent, labels.assign(domain=np.where(solo, "Solo", others)), "domain")
        titles = [ax.get_title() for ax in fig.axes if ax.get_title().startswith("LDA")]
        assert len(titles) == 5 and all(title.endswith(end) for title in titles), titles
        plt.close(fig)


def test_the_text_of_each_new_figure_is_readable_on_a_github_page(quality, latents):
    """Each figure is WIDTH wide. Each text of a figure is MIN_TEXT_PX high or more when a page shows the figure
    PAGE_PX wide."""
    labels, latent, projections = latents
    layer_quality, layer_similarity = layer_results()
    figures = {"views": plots.view_figure(projections, latent, labels, "domain"),
               "pca_dataset": plots.pca_figure(projections, labels),
               "probes": plots.probes_figure(quality, held_out_seeds()),
               "rotation": plots.rotation_figure(result("rotation"), 5),
               "gift_eval_quality": plots.gift_eval_figure(result("gift_eval_scores")["context_8192"], quality),
               "spectrum": plots.spectrum_figure(layer_quality),
               "similarity": plots.similarity_figure(result("similarity")),
               "cka_maps": plots.cka_maps_figure(layer_similarity)}
    sizes = {name: plots.text_px(fig) for name, fig in figures.items()}
    widths = {name: fig.get_figwidth() for name, fig in figures.items()}
    plt.close("all")
    assert all(size >= plots.MIN_TEXT_PX for size in sizes.values()), sizes
    assert set(widths.values()) == {plots.WIDTH}, widths
