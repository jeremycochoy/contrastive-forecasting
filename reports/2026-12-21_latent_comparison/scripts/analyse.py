"""The measures of issue #525 on the latents of extract.py (latent_metrics.py).

    python3 analyse.py --latents <folder> --out <results folder> [--jobs 5] [--draws 200] [--seeds 5]

The latent of a model is its last state: h for the cf runs, the out_norm state for the 2 Timestral models. The
results folder gets 4 JSON files:

- quality.json: for each model, the eigenvalues of the covariance of its latent, RankMe (also of each layer), the 5
  probes of each label on held-out series (latent_metrics.probe_scores), and the held-out balanced accuracy of the LDA
  view of each label of VIEWS.
- similarity.json: for each pair of models, linear CKA with its bootstrap interval and the mutual kNN alignment with its
  chance level. Then the layer x layer CKA map of each pair of models, and of each model with itself.
- rotation.json: for each pair in both directions and each normalization, the scores of the 3 maps of rotation_fit, the
  mean and the standard deviation over the seeds of the split.
- meta.json: the meta.json of the latents, and the settings of the analysis.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
import latent_metrics as LM  # noqa: E402  (models.py puts the repository on the path)
import score  # noqa: E402

LABELS = ("dataset", "frequency", "domain", "term")
VIEWS = ("domain", "frequency", "term", "observed_bin")   # the labels of the views with all the classes in one panel
# The views give one hue to each class, of 7 hues: the 10 frequencies go in 7 groups of periods.
FREQUENCY_GROUPS = {"10S": "10S", "5T": "5T, 10T, 15T", "10T": "5T, 10T, 15T", "15T": "5T, 10T, 15T", "H": "H",
                    "D": "D", "W": "W", "M": "M", "Q": "Q, A", "A": "Q, A"}
K = 10        # the neighbours of the kNN probe and of the mutual kNN alignment
PAIRS = list(itertools.combinations(models.MODELS, 2))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--latents", required=True, help="the folder of extract.py")
    p.add_argument("--out", required=True, help="the folder of the JSON files")
    p.add_argument("--jobs", type=int, default=5, help="the processes of the search of C of the probes")
    p.add_argument("--draws", type=int, default=200, help="the bootstrap draws of each CKA interval")
    p.add_argument("--seeds", type=int, default=5, help="the seeds of the split of each rotation fit")
    return p.parse_args(argv)


def load(folder):
    """(labels, {model: states [windows, layers, width] float64})."""
    labels = pd.read_csv(folder / "labels.csv", keep_default_na=False)
    return labels, {name: np.load(folder / f"{models.FILES[name]}.npy").astype(np.float64) for name in models.MODELS}


def layer_names(name, states):
    """The names of the states of a model: "block i" then "out_norm" (Timestral), else "layer i" then "h"."""
    layer, last = ("block", "out_norm") if name in models.TIMESTRAL_RUNS else ("layer", "h")
    return [f"{layer} {i + 1}" for i in range(states.shape[1] - 1)] + [last]


def probe_rows(labels, label):
    """The rows of the probe of a label: all of them, or for "term" the rows of the 21 datasets with 3 terms
    (score.MED_LONG). On the other datasets the term is always "short": there the dataset gives the term."""
    if label == "term":
        return labels["dataset_name"].isin(score.MED_LONG).to_numpy()
    return np.ones(len(labels), dtype=bool)


def view_labels(labels, column):
    """(rows, classes): the bool mask of the windows of the view of a label of VIEWS, and their classes. The frequency
    goes in FREQUENCY_GROUPS. The term reads the 21 datasets with 3 terms (probe_rows)."""
    rows = probe_rows(labels, column)
    values = labels[column].to_numpy()[rows]
    return rows, np.array([FREQUENCY_GROUPS[v] for v in values]) if column == "frequency" else values


def lda_scores(z, labels):
    """{label: {"accuracy", "chance", "windows"}}: the held-out balanced accuracy of the LDA view (LM.lda_view) of each
    label of VIEWS, with fewer than 2 classes skipped."""
    out = {}
    for column in VIEWS:
        rows, values = view_labels(labels, column)
        if len(np.unique(values)) < 2:
            continue
        test, _, accuracy = LM.lda_view(z[rows], values, labels["series"].to_numpy()[rows])
        out[column] = {"accuracy": accuracy, "chance": 1.0 / len(np.unique(values)), "windows": len(test)}
    return out


def probes(z, labels, jobs):
    """{label: probe_scores}, or {"skipped": why} for a label with fewer than 2 classes of 2 series or more."""
    out = {}
    for label in LABELS:
        rows = probe_rows(labels, label)
        y, groups = labels[label].to_numpy()[rows], labels["series"].to_numpy()[rows]
        series = pd.Series(groups).groupby(y).nunique()
        if (series >= 2).sum() < 2:
            out[label] = {"skipped": "fewer than 2 classes of 2 series or more"}
            continue
        started = time.time()
        out[label] = LM.probe_scores(z[rows], y, groups, k=K, jobs=jobs)
        print(f"probes of {label}: {time.time() - started:.0f} s", flush=True)
    return out


def quality(states, labels, jobs):
    out = {}
    for name in models.MODELS:
        z = states[name][:, -1]
        out[name] = {"width": z.shape[1], "rankme": LM.rankme(z), "spectrum": LM.covariance_spectrum(z).tolist(),
                     "rankme_layers": [LM.rankme(states[name][:, i]) for i in range(states[name].shape[1])],
                     "layers": layer_names(name, states[name]), "probes": probes(z, labels, jobs),
                     "lda": lda_scores(z, labels)}
        print(f"quality of {name}: RankMe {out[name]['rankme']:.1f}", flush=True)
    return out


def similarity(states, draws):
    pairs, near = [], {name: LM.neighbours(s[:, -1], K) for name, s in states.items()}
    for a, b in PAIRS:
        x, y = states[a][:, -1], states[b][:, -1]
        low, high = LM.cka_interval(x, y, draws=draws)
        pairs.append({"a": a, "b": b, "cka": LM.linear_cka(x, y), "cka_low": low, "cka_high": high,
                      "mutual_knn": LM.knn_overlap(near[a], near[b]), "mutual_knn_chance": K / (len(x) - 1)})
        print(f"similarity of {a} and {b}: CKA {pairs[-1]['cka']:.3f}", flush=True)
    by_layer = {name: list(s.transpose(1, 0, 2)) for name, s in states.items()}
    maps = [{"a": a, "b": b, "cka": LM.cka_map(by_layer[a], by_layer[b]).tolist()}
            for a, b in itertools.combinations_with_replacement(models.MODELS, 2)]
    return {"pairs": pairs, "maps": maps, "layers": {name: layer_names(name, s) for name, s in states.items()}}


def mean_std(fits):
    """{map: {score: the mean over the fits, score_std: the standard deviation}}."""
    out = {}
    for m in fits[0]:
        values = {s: np.array([fit[m][s] for fit in fits]) for s in fits[0][m]}
        out[m] = {**{s: float(v.mean()) for s, v in values.items()},
                  **{f"{s}_std": float(v.std()) for s, v in values.items()}}
    return out


def rotation(states, labels, seeds):
    out, groups = [], labels["series"].to_numpy()
    for (a, b), how in itertools.product(PAIRS, LM.NORMALIZATIONS):
        for source, target in ((a, b), (b, a)):
            fits = [LM.rotation_fit(states[source][:, -1], states[target][:, -1], groups, how, seed)
                    for seed in range(seeds)]
            out.append({"source": source, "target": target, "normalization": how, **mean_std(fits)})
            print(f"rotation {source} -> {target} ({how}): R^2 {out[-1]['procrustes']['r2']:.3f}", flush=True)
    return out


def main(argv=None):
    args = parse_args(argv)
    started, folder, out = time.time(), Path(args.latents), Path(args.out)
    labels, states = load(folder)
    out.mkdir(parents=True, exist_ok=True)
    results = {"quality": lambda: quality(states, labels, args.jobs),
               "similarity": lambda: similarity(states, args.draws),
               "rotation": lambda: rotation(states, labels, args.seeds)}
    for name, compute in results.items():
        (out / f"{name}.json").write_text(json.dumps(compute(), indent=1))
    settings = {"windows": len(labels), "k": K, "c_grid": LM.C_GRID, "search_folds": LM.SEARCH_FOLDS,
                "draws": args.draws, "seeds": args.seeds, "test_share": 0.2, "seconds": round(time.time() - started)}
    meta = json.loads((folder / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps({"latents": meta, "analysis": settings}, indent=1))
    print(f"{len(labels)} windows in {time.time() - started:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
