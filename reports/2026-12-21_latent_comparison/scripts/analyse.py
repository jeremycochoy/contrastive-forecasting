"""The measures of issue #525 on the latents of extract.py (latent_metrics.py).

    python3 analyse.py --latents <folder> --out <results folder> [--jobs 5] [--draws 200] [--seeds 5]
                       [--held-out-seeds 10] [--parts quality similarity rotation baseline held_out_seeds]

The latent of a model is its last state: h for the cf runs, the out_norm state for the 2 Timestral models. A group
of windows: a series with the copies of its windows in other series (latent_metrics.linked_groups). The splits, the
bootstrap draws and the neighbours read these groups. The results folder gets one JSON file for each part of PARTS,
and meta.json:

- quality.json: for each model, the eigenvalues of the covariance of its latent, RankMe (also of each layer), the 5
  probes of each label on held-out groups (latent_metrics.probe_scores), and the held-out balanced accuracy of the LDA
  view of each label of VIEWS. The label HELD_OUT: the domain probe on held-out datasets.
- similarity.json: for each pair of models, linear CKA with its bootstrap interval and the mutual kNN alignment with its
  chance level. Then the layer x layer CKA map of each pair of models, and of each model with itself.
- rotation.json: for each pair in both directions and each normalization, the scores of the 3 maps of rotation_fit, the
  mean and the standard deviation over the seeds of the split, and the alpha of the ridge map of each seed.
- baseline.json: the 5 probes of HELD_OUT on the one-hot code of the frequency alone, no latent (baseline).
- held_out_seeds.json: the 5 probes of HELD_OUT on random splits of the datasets, on the latent of each model and on
  the frequency alone. For each probe, the mean and the standard deviation of the accuracy over the splits, and of the
  difference latent minus frequency on the same split, with the count of the splits where it is above 0
  (held_out_seeds).
- meta.json: the meta.json of the latents, the counts of the windows and of the groups, and the record of each part:
  its settings, the git commit of the code and its time in seconds.

With --parts, a run computes only these parts. The JSON files of the other parts and their records in meta.json stay.
These files must be in the results folder and come from the same latents: else the run stops before the load.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
import latent_metrics as LM  # noqa: E402  (models.py puts the repository on the path)
import latents  # noqa: E402
import score  # noqa: E402

# The domain probe with whole datasets on each side. In the probe by series, each held-out series comes from a dataset
# that the fit saw, and the dataset gives the domain. The C search of HELD_OUT holds out series of the fit datasets.
HELD_OUT = "domain, held-out datasets"
LABELS = ("dataset", "frequency", "domain", "term", HELD_OUT)
VIEWS = ("domain", "frequency", "term", "observed_bin")   # the labels of the views with all the classes in one panel
# The views give one hue to each class, of 7 hues: the 10 frequencies go in 7 groups of periods.
FREQUENCY_GROUPS = {"10S": "10S", "5T": "5T, 10T, 15T", "10T": "5T, 10T, 15T", "15T": "5T, 10T, 15T", "H": "H",
                    "D": "D", "W": "W", "M": "M", "Q": "Q, A", "A": "Q, A"}
K = 10        # the neighbours of the kNN probe and of the mutual kNN alignment
PAIRS = list(itertools.combinations(models.MODELS, 2))
PARTS = ("quality", "similarity", "rotation", "baseline", "held_out_seeds")   # the parts: one JSON file each
FREQUENCY = "the frequency alone"   # the feature of the parts baseline and held_out_seeds: no latent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--latents", required=True, help="the folder of extract.py")
    p.add_argument("--out", required=True, help="the folder of the JSON files")
    p.add_argument("--jobs", type=int, default=5,
                   help="the processes of the probes: one model and label each, or one feature and seed each")
    p.add_argument("--draws", type=int, default=200, help="the bootstrap draws of each CKA interval")
    p.add_argument("--seeds", type=int, default=5, help="the seeds of the split of each rotation fit")
    p.add_argument("--held-out-seeds", type=int, default=10, help="the random splits of the datasets of held_out_seeds")
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS),
                   help="the parts to compute: the JSON files of the other parts stay in --out")
    return p.parse_args(argv)


def load(folder):
    """(labels, {model: states [windows, layers, width] float64}): latents.load_latents, which checks the rows and the
    values. labels gets 2 columns of groups (LM.linked_groups): "group", the series with the copies of their windows,
    and "dataset_group", the datasets with the copies."""
    labels, arrays = latents.load_latents(folder, [models.FILES[name] for name in models.MODELS])
    labels["group"] = LM.linked_groups(labels["series"], labels["window_id"])
    labels["dataset_group"] = LM.linked_groups(labels["dataset"], labels["window_id"])
    return labels, {name: arrays[models.FILES[name]] for name in models.MODELS}


def layer_names(name, states):
    """The names of the states of a model: "block i" then "out_norm" (Timestral), else "layer i" then "h"."""
    layer, last = ("block", "out_norm") if name in models.TIMESTRAL_RUNS else ("layer", "h")
    return [f"{layer} {i + 1}" for i in range(states.shape[1] - 1)] + [last]


def probe_rows(labels, label):
    """The rows of the probe or the view of a label: all of them, or for "term" the rows of the 21 datasets with 3 terms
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
        test, _, accuracy = LM.lda_view(z[rows], values, labels["group"].to_numpy()[rows])
        out[column] = {"accuracy": accuracy, "chance": 1.0 / len(np.unique(values)), "windows": len(test)}
    return out


def probe(name, z, labels, label, seed=0, split=LM.half_split):
    """LM.probe_scores of one model and one label with the halves of ``split`` and ``seed``, or {"skipped": why} with
    fewer than 2 classes left. HELD_OUT: the domain, whole datasets on each side ("dataset_group"), the folds of the C
    search by "group"."""
    rows, started = probe_rows(labels, label), time.time()
    column, unit = ("domain", "dataset_group") if label == HELD_OUT else (label, "group")
    try:
        out = LM.probe_scores(z[rows], labels[column].to_numpy()[rows], labels[unit].to_numpy()[rows], seed=seed, k=K,
                              search_groups=labels["group"].to_numpy()[rows], split=split)
    except LM.TooFewClasses as error:
        return {"skipped": str(error)}
    print(f"probes of {name}, {label}: {time.time() - started:.0f} s", flush=True)
    return out


def probes(states, labels, jobs):
    """{model: {label: probe}} in ``jobs`` processes. All the fits of one probe_scores stay in one process: thus it
    counts their convergence warnings."""
    tasks = list(itertools.product(models.MODELS, LABELS))
    last = {name: np.ascontiguousarray(s[:, -1]) for name, s in states.items()}   # joblib maps each array once
    done = Parallel(n_jobs=jobs)(delayed(probe)(name, last[name], labels, label) for name, label in tasks)
    out = {name: {} for name in models.MODELS}
    for (name, label), result in zip(tasks, done):
        out[name][label] = result
    return out


def quality(states, labels, jobs):
    out, scores = {}, probes(states, labels, jobs)
    for name in models.MODELS:
        z = states[name][:, -1]
        out[name] = {"width": z.shape[1], "rankme": LM.rankme(z), "spectrum": LM.covariance_spectrum(z).tolist(),
                     "rankme_layers": [LM.rankme(states[name][:, i]) for i in range(states[name].shape[1])],
                     "layers": layer_names(name, states[name]), "probes": scores[name], "lda": lda_scores(z, labels)}
        print(f"quality of {name}: RankMe {out[name]['rankme']:.1f}", flush=True)
    return out


def similarity(states, labels, draws):
    """The CKA interval draws the groups. The neighbours of a window leave out the windows of its group, and each set
    of identical windows takes one place."""
    groups, identity = labels["group"].to_numpy(), labels["window_id"].to_numpy()
    pairs, near = [], {name: LM.neighbours(s[:, -1], K, groups, identity) for name, s in states.items()}
    chance = LM.knn_chance(groups, K, identity)
    for a, b in PAIRS:
        x, y = states[a][:, -1], states[b][:, -1]
        low, high = LM.cka_interval(x, y, groups, draws=draws)
        pairs.append({"a": a, "b": b, "cka": LM.linear_cka(x, y), "cka_low": low, "cka_high": high,
                      "mutual_knn": LM.knn_overlap(near[a], near[b]), "mutual_knn_chance": chance})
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
    """The splits hold out groups. The top-1 retrieval gives one identity to identical windows."""
    out, groups, identity = [], labels["group"].to_numpy(), labels["window_id"].to_numpy()
    for (a, b), how in itertools.product(PAIRS, LM.NORMALIZATIONS):
        for source, target in ((a, b), (b, a)):
            fits = [LM.rotation_fit(states[source][:, -1], states[target][:, -1], groups, how, seed, identity)
                    for seed in range(seeds)]
            alphas = [fit.pop("ridge_alpha") for fit in fits]
            out.append({"source": source, "target": target, "normalization": how, **mean_std(fits),
                        "ridge_alphas": alphas})
            print(f"rotation {source} -> {target} ({how}): R^2 {out[-1]['procrustes']['r2']:.3f}", flush=True)
    return out


def baseline(labels):
    """The probes of HELD_OUT on the one-hot code of the frequency alone, no latent. It calls probe: thus the split, the
    C search and the probes are those of quality.json. A latent that scores no higher shows no more of the domain than
    its frequency (10S, Q and A each occur in one domain only). columns: the frequencies of the code."""
    code = pd.get_dummies(labels["frequency"], dtype=float)
    return {"label": HELD_OUT, "feature": "frequency", "columns": [str(c) for c in code.columns],
            **probe("the frequency alone", code.to_numpy(), labels, HELD_OUT)}


def held_out_seeds(states, labels, jobs, seeds):
    """{"label", "seeds", "kept_seeds", "summary", "fits"}: the probes of HELD_OUT with the seeds 0 to ``seeds`` - 1 of
    LM.random_half_split, on the latent of each model and on the one-hot code of baseline. On the datasets of #525, the
    seeds of half_split move no dataset of Energy or Transport. On one seed, each feature has the same split and the
    same folds of the C search. fits: {feature: [the probe of each seed]}, in ``jobs`` processes, one feature and seed
    each. kept_seeds: the seeds with 2 classes or more. summary: seed_summary."""
    features = {name: np.ascontiguousarray(s[:, -1]) for name, s in states.items()}
    features[FREQUENCY] = pd.get_dummies(labels["frequency"], dtype=float).to_numpy()   # the code of baseline
    tasks = list(itertools.product(range(seeds), features))
    done = Parallel(n_jobs=jobs)(delayed(probe)(f"{name}, seed {seed}", features[name], labels, HELD_OUT, seed,
                                                LM.random_half_split) for seed, name in tasks)
    fits = {name: [] for name in features}
    for (_, name), result in zip(tasks, done):   # the tasks go seed by seed
        fits[name].append(result)
    kept = [seed for seed, fit in enumerate(fits[FREQUENCY]) if "skipped" not in fit]   # the split reads no feature
    return {"label": HELD_OUT, "seeds": seeds, "kept_seeds": kept, "summary": seed_summary(fits, kept), "fits": fits}


def seed_summary(fits, kept):
    """{feature: {probe: {"accuracy", "accuracy_std"}}} over the seeds ``kept``: the mean and the standard deviation of
    the accuracy (divided by the count of the seeds, as in rotation.json). A model also gets "difference" and
    "difference_std": the same for its accuracy minus that of FREQUENCY on the same seed, and "seeds_above": the count
    of the seeds where that difference is above 0. {} with no seed kept."""
    if not kept:
        return {}
    accuracy = {name: np.array([[runs[s]["probes"][p]["accuracy"] for s in kept] for p in LM.PROBES])
                for name, runs in fits.items()}   # [probes, seeds]
    out = {}
    for name, values in accuracy.items():
        out[name] = {p: {"accuracy": float(v.mean()), "accuracy_std": float(v.std())}
                     for p, v in zip(LM.PROBES, values)}
        if name != FREQUENCY:
            for row, d in zip(out[name].values(), values - accuracy[FREQUENCY]):
                row.update(difference=float(d.mean()), difference_std=float(d.std()), seeds_above=int(sum(d > 0)))
    return out


def part_settings(part, args):
    """The settings of a part of PARTS, for its record in meta.json."""
    probes = {"k": K, "c_grids": {name: grid for name, (_, grid) in LM.PROBES.items()}, "search_folds": LM.SEARCH_FOLDS}
    return {"quality": probes,
            "similarity": {"k": K, "draws": args.draws},
            "rotation": {"seeds": args.seeds, "test_share": 0.2, "ridge_alphas": LM.RIDGE_ALPHAS.tolist(),
                         "search_folds": LM.SEARCH_FOLDS},
            "baseline": {**probes, "feature": "frequency"},
            "held_out_seeds": {**probes, "feature": "frequency", "seeds": args.held_out_seeds,
                               "split": "random_half_split"}}[part]


def kept_records(out, parts, latents_meta):
    """{part: record}: the records in out/meta.json of the parts of PARTS that are not in ``parts``. Their JSON files
    stay. Stop when one of these files is missing, or when out/meta.json comes from other latents: all the files of a
    results folder come from one latents folder. A meta.json with no records of parts (before --parts) gives its whole
    analysis record to each kept part."""
    kept = [part for part in PARTS if part not in parts]
    missing = [f"{part}.json" for part in kept if not (out / f"{part}.json").is_file()]
    if missing:
        raise SystemExit(f"{out}: no {', '.join(missing)}: add these parts to --parts")
    if not kept:
        return {}
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").is_file() else {}
    if meta.get("latents") != latents_meta:
        raise SystemExit(f"{out}/meta.json is missing or comes from other latents: compute all the parts")
    return {part: meta["analysis"].get("parts", {}).get(part, meta["analysis"]) for part in kept}


def main(argv=None):
    args = parse_args(argv)
    started, folder, out = time.time(), Path(args.latents), Path(args.out)
    latents_meta = json.loads((folder / "meta.json").read_text())
    records = kept_records(out, args.parts, latents_meta)
    labels, states = load(folder)
    out.mkdir(parents=True, exist_ok=True)
    compute = {"quality": lambda: quality(states, labels, args.jobs),
               "similarity": lambda: similarity(states, labels, args.draws),
               "rotation": lambda: rotation(states, labels, args.seeds),
               "baseline": lambda: baseline(labels),
               "held_out_seeds": lambda: held_out_seeds(states, labels, args.jobs, args.held_out_seeds)}
    code = subprocess.run(["git", "-C", str(models.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    analysis = {"windows": len(labels), "groups": int(labels["group"].nunique()),
                "series": int(labels["series"].nunique()), "distinct_windows": int(labels["window_id"].nunique())}
    for part in (p for p in PARTS if p in args.parts):   # after each part, meta.json holds the records of the files
        part_started = time.time()
        (out / f"{part}.json").write_text(json.dumps(compute[part](), indent=1))
        records[part] = {**part_settings(part, args), "code": code.stdout.strip(),
                         "seconds": round(time.time() - part_started)}
        analysis["parts"] = {p: records[p] for p in PARTS if p in records}
        (out / "meta.json").write_text(json.dumps({"latents": latents_meta, "analysis": analysis}, indent=1))
    print(f"{len(labels)} windows in {time.time() - started:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
