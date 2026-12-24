"""The measures of issue #525 on the latents of extract.py (latent_metrics.py).

    python3 analyse.py --latents <folder> --out <results folder> [--jobs 5] [--draws 200] [--seeds 5]
                       [--held-out-seeds 10] [--parts quality similarity rotation baseline held_out_seeds]

The latent of a model is the state that the meta.json of the latents names (models.state_names): h for the cf runs, the
norm of the time attention of block 8 for the 2 Timestral models. The analysis drops the windows with no observed value
(load). A group of windows: a series with the copies of its windows in other series (latent_metrics.linked_groups). The
splits, the bootstrap draws and the neighbours read these groups. The results folder gets one JSON file for each part
of PARTS, and meta.json:

- quality.json: for each model, the eigenvalues of the covariance of its latent, RankMe (also of each state), the 5
  probes of each label on held-out groups (latent_metrics.probe_scores), and the held-out balanced accuracy of the LDA
  view of each label of VIEWS. The label HELD_OUT: the domain probe on held-out datasets.
- similarity.json: for each pair of models, linear CKA with its bootstrap interval and the mutual kNN alignment with its
  chance level. Then the state x state CKA map of each pair of models, and of each model with itself: all the states,
  also the 2 Timestral states that feed no forecast (models.NO_FORECAST).
- rotation.json: for each pair in both directions and each normalization, the scores of the 3 maps of rotation_fit, the
  mean and the standard deviation over the seeds of the split, and the alpha of the ridge map of each seed.
- baseline.json: the probes FREQUENCY_PROBES of HELD_OUT on the one-hot code of the frequency alone, no latent.
- held_out_seeds.json: the probes of HELD_OUT on random splits of the datasets, on the latent of each model (5 probes)
  and on the frequency alone (FREQUENCY_PROBES). For each probe, the mean and the standard deviation of the accuracy
  over the splits, and of the difference latent minus frequency on the same split, with the count of the splits where
  it is above 0 (held_out_seeds).
- meta.json: the meta.json of the latents, the counts of the windows (also of the dropped windows) and of the groups,
  and the record of each part: its settings, the git commit of the code and its time in seconds.

With --parts, a run computes only these parts. The JSON files of the other parts and their records in meta.json stay.
These files must be in the results folder and come from the same latents: else the run stops before the load.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from dataclasses import dataclass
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
# The probes of FREQUENCY: no kNN. On the one-hot code, each cosine distance is 0 or 1: the 10 neighbours tie, and the
# row order picks them (the kNN score went from 0.107 to 0.350 over 30 row orders).
FREQUENCY_PROBES = tuple(name for name in LM.PROBES if name != "knn")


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


@dataclass
class Extraction:
    """The latents of extract.py with no window that has no observed value (load)."""
    labels: pd.DataFrame   # one row for each window, with the columns of groups "group" and "dataset_group"
    states: dict           # {model: [windows, states, width] float64}, the states in the order of the pass
    names: dict            # {model: the names of its states}
    latent_names: dict     # {model: the name of the state that is its latent}
    dropped: int           # the windows with no observed value

    def latent(self, name):
        """[windows, width]: the latent of the model ``name``, its state of the name latent_names[name]."""
        return self.states[name][:, self.names[name].index(self.latent_names[name])]


def load(folder):
    """The Extraction of the latents folder: latents.load_latents, which checks the rows and the values, then the names
    of the states and of the latent of each model from meta.json. The rows of the windows with no observed value go
    out: these windows have no content, and all have the same window_id, thus they would join their series and their
    datasets into one group. labels gets 2 columns of groups (LM.linked_groups): "group", the series with the copies of
    their windows, and "dataset_group", the datasets with the copies."""
    meta = json.loads((Path(folder) / "meta.json").read_text())
    if "latent" not in meta:
        raise SystemExit(f"{folder}/meta.json names no latent: extract the latents again (run.sh, a new LATENTS)")
    labels, arrays = latents.load_latents(folder, [models.FILES[name] for name in models.MODELS])
    kept = labels["observed"].to_numpy() > 0
    labels = labels[kept].reset_index(drop=True)
    labels["group"] = LM.linked_groups(labels["series"], labels["window_id"])
    labels["dataset_group"] = LM.linked_groups(labels["dataset"], labels["window_id"])
    states = {name: arrays[models.FILES[name]][kept] for name in models.MODELS}
    return Extraction(labels, states, {name: meta["states"][name] for name in models.MODELS},
                      {name: meta["latent"][name] for name in models.MODELS}, int((~kept).sum()))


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
    """{label: {"accuracy", "chance", "windows", "dropped"}}: the held-out balanced accuracy of the LDA view
    (LM.lda_view) of each label of VIEWS, and the classes that the view drops. A label with fewer than 2 classes gets
    {"skipped": why}."""
    out = {}
    for column in VIEWS:
        rows, values = view_labels(labels, column)
        try:
            test, _, accuracy, dropped = LM.lda_view(z[rows], values, labels["group"].to_numpy()[rows])
        except LM.TooFewClasses as error:
            out[column] = {"skipped": str(error)}
            continue
        out[column] = {"accuracy": accuracy, "chance": 1.0 / len(np.unique(values[test])), "windows": len(test),
                       "dropped": dropped}
    return out


def probe(name, z, labels, label, seed=0, split=LM.half_split, probes=None):
    """LM.probe_scores of one model and one label with the halves of ``split`` and ``seed``, or {"skipped": why} with
    fewer than 2 classes left. ``probes``: the names of the probes, by default all. HELD_OUT: the domain, whole datasets
    on each side ("dataset_group"), the folds of the C search by "group"."""
    rows, started = probe_rows(labels, label), time.time()
    column, unit = ("domain", "dataset_group") if label == HELD_OUT else (label, "group")
    try:
        out = LM.probe_scores(z[rows], labels[column].to_numpy()[rows], labels[unit].to_numpy()[rows], seed=seed, k=K,
                              search_groups=labels["group"].to_numpy()[rows], split=split, names=probes)
    except LM.TooFewClasses as error:
        return {"skipped": str(error)}
    print(f"probes of {name}, {label}: {time.time() - started:.0f} s", flush=True)
    return out


def probes(latent, labels, jobs):
    """{model: {label: probe}} of the latents {model: [windows, width]}, in ``jobs`` processes. All the fits of one
    probe_scores stay in one process: thus it counts their convergence warnings."""
    tasks = list(itertools.product(models.MODELS, LABELS))
    latent = {name: np.ascontiguousarray(z) for name, z in latent.items()}   # joblib maps each array once
    done = Parallel(n_jobs=jobs)(delayed(probe)(name, latent[name], labels, label) for name, label in tasks)
    out = {name: {} for name in models.MODELS}
    for (name, label), result in zip(tasks, done):
        out[name][label] = result
    return out


def quality(data, jobs):
    """The quality of the latent of each model of the Extraction ``data``, and RankMe of each of its states. "layers":
    the names of the states, "latent": the name of the latent."""
    out, scores = {}, probes({name: data.latent(name) for name in models.MODELS}, data.labels, jobs)
    for name in models.MODELS:
        z, states = data.latent(name), data.states[name]
        out[name] = {"width": z.shape[1], "rankme": LM.rankme(z), "spectrum": LM.covariance_spectrum(z).tolist(),
                     "rankme_layers": [LM.rankme(states[:, i]) for i in range(states.shape[1])],
                     "layers": data.names[name], "latent": data.latent_names[name], "probes": scores[name],
                     "lda": lda_scores(z, data.labels)}
        print(f"quality of {name}: RankMe {out[name]['rankme']:.1f}", flush=True)
    return out


def similarity(data, draws):
    """The CKA and the mutual kNN of the latents, and the CKA maps of all the states. The CKA interval draws the groups.
    The neighbours of a window leave out the windows of its group, and each set of identical windows takes one
    place."""
    labels, latent = data.labels, {name: data.latent(name) for name in models.MODELS}
    groups, identity = labels["group"].to_numpy(), labels["window_id"].to_numpy()
    pairs, near = [], {name: LM.neighbours(z, K, groups, identity) for name, z in latent.items()}
    chance = LM.knn_chance(groups, K, identity)
    for a, b in PAIRS:
        low, high = LM.cka_interval(latent[a], latent[b], groups, draws=draws)
        pairs.append({"a": a, "b": b, "cka": LM.linear_cka(latent[a], latent[b]), "cka_low": low, "cka_high": high,
                      "mutual_knn": LM.knn_overlap(near[a], near[b]), "mutual_knn_chance": chance})
        print(f"similarity of {a} and {b}: CKA {pairs[-1]['cka']:.3f}", flush=True)
    by_state = {name: list(s.transpose(1, 0, 2)) for name, s in data.states.items()}
    maps = [{"a": a, "b": b, "cka": LM.cka_map(by_state[a], by_state[b]).tolist()}
            for a, b in itertools.combinations_with_replacement(models.MODELS, 2)]
    return {"pairs": pairs, "maps": maps, "layers": data.names, "latent": data.latent_names}


def mean_std(fits):
    """{map: {score: the mean over the fits, score_std: the standard deviation}}."""
    out = {}
    for m in fits[0]:
        values = {s: np.array([fit[m][s] for fit in fits]) for s in fits[0][m]}
        out[m] = {**{s: float(v.mean()) for s, v in values.items()},
                  **{f"{s}_std": float(v.std()) for s, v in values.items()}}
    return out


def rotation(data, seeds):
    """The rotation fits between the latents. The splits hold out groups. The top-1 retrieval gives one identity to
    identical windows."""
    out, groups, identity = [], data.labels["group"].to_numpy(), data.labels["window_id"].to_numpy()
    for (a, b), how in itertools.product(PAIRS, LM.NORMALIZATIONS):
        for source, target in ((a, b), (b, a)):
            fits = [LM.rotation_fit(data.latent(source), data.latent(target), groups, how, seed, identity)
                    for seed in range(seeds)]
            alphas = [fit.pop("ridge_alpha") for fit in fits]
            out.append({"source": source, "target": target, "normalization": how, **mean_std(fits),
                        "ridge_alphas": alphas})
            print(f"rotation {source} -> {target} ({how}): R^2 {out[-1]['procrustes']['r2']:.3f}", flush=True)
    return out


def baseline(labels):
    """The probes FREQUENCY_PROBES of HELD_OUT on the one-hot code of the frequency alone, no latent. It calls probe:
    thus the split, the C search and the probes are those of quality.json. A latent that scores no higher shows no more
    of the domain than its frequency (10S, Q and A each occur in one domain only). columns: the frequencies of the
    code."""
    code = pd.get_dummies(labels["frequency"], dtype=float)
    return {"label": HELD_OUT, "feature": "frequency", "columns": [str(c) for c in code.columns],
            **probe("the frequency alone", code.to_numpy(), labels, HELD_OUT, probes=FREQUENCY_PROBES)}


def held_out_seeds(data, jobs, seeds):
    """{"label", "seeds", "kept_seeds", "summary", "fits"}: the probes of HELD_OUT with the seeds 0 to ``seeds`` - 1 of
    LM.random_half_split, on the latent of each model of the Extraction ``data`` and on the one-hot code of baseline
    (FREQUENCY_PROBES). On the datasets of #525, the seeds of half_split move no dataset of Energy or Transport. On one
    seed, each feature has the same split and the same folds of the C search. fits: {feature: [the probe of each
    seed]}, in ``jobs`` processes, one feature and seed each. kept_seeds: the seeds with 2 classes or more. summary:
    seed_summary."""
    labels, features = data.labels, {name: np.ascontiguousarray(data.latent(name)) for name in models.MODELS}
    features[FREQUENCY] = pd.get_dummies(labels["frequency"], dtype=float).to_numpy()   # the code of baseline
    tasks = list(itertools.product(range(seeds), features))
    done = Parallel(n_jobs=jobs)(delayed(probe)(f"{name}, seed {seed}", features[name], labels, HELD_OUT, seed,
                                                LM.random_half_split, FREQUENCY_PROBES if name == FREQUENCY else None)
                                 for seed, name in tasks)
    fits = {name: [] for name in features}
    for (_, name), result in zip(tasks, done):   # the tasks go seed by seed
        fits[name].append(result)
    kept = [seed for seed, fit in enumerate(fits[FREQUENCY]) if "skipped" not in fit]   # the split reads no feature
    return {"label": HELD_OUT, "seeds": seeds, "kept_seeds": kept, "summary": seed_summary(fits, kept), "fits": fits}


def seed_summary(fits, kept):
    """{feature: {probe: {"accuracy", "accuracy_std"}}} over the seeds ``kept``, for the probes of each feature: the
    mean and the standard deviation of the accuracy (divided by the count of the seeds, as in rotation.json). For each
    probe of FREQUENCY, a model also gets "difference" and "difference_std": the same for its accuracy minus that of
    FREQUENCY on the same seed, and "seeds_above": the count of the seeds where that difference is above 0. The kNN of a
    model gets no difference: FREQUENCY has no kNN. {} with no seed kept."""
    if not kept:
        return {}
    accuracy = {name: {p: np.array([runs[s]["probes"][p]["accuracy"] for s in kept]) for p in runs[kept[0]]["probes"]}
                for name, runs in fits.items()}   # {feature: {probe: [seeds]}}
    out = {}
    for name, values in accuracy.items():
        out[name] = {p: {"accuracy": float(v.mean()), "accuracy_std": float(v.std())} for p, v in values.items()}
        if name != FREQUENCY:
            for p, frequency in accuracy[FREQUENCY].items():
                d = values[p] - frequency
                out[name][p].update(difference=float(d.mean()), difference_std=float(d.std()),
                                    seeds_above=int(sum(d > 0)))
    return out


def part_settings(part, args):
    """The settings of a part of PARTS, for its record in meta.json."""
    probes = {"k": K, "c_grids": {name: grid for name, (_, grid) in LM.PROBES.items()}, "search_folds": LM.SEARCH_FOLDS}
    return {"quality": probes,
            "similarity": {"k": K, "draws": args.draws},
            "rotation": {"seeds": args.seeds, "test_share": 0.2, "ridge_alphas": LM.RIDGE_ALPHAS.tolist(),
                         "search_folds": LM.SEARCH_FOLDS},
            "baseline": {**probes, "feature": "frequency", "feature_probes": list(FREQUENCY_PROBES)},
            "held_out_seeds": {**probes, "feature": "frequency", "feature_probes": list(FREQUENCY_PROBES),
                               "seeds": args.held_out_seeds, "split": "random_half_split"}}[part]


def kept_records(out, parts, latents_meta):
    """{part: record}: the records in out/meta.json of the parts of PARTS that are not in ``parts``. Their JSON files
    stay. Stop when one of these files is missing, or when out/meta.json comes from other latents: all the files of a
    results folder come from one latents folder. A meta.json with no records of parts (before --parts) gives its whole
    analysis record to each kept part. Else stop when a kept part has no record: a run that stops after a part leaves
    the JSON files of the next parts from other latents."""
    kept = [part for part in PARTS if part not in parts]
    missing = [f"{part}.json" for part in kept if not (out / f"{part}.json").is_file()]
    if missing:
        raise SystemExit(f"{out}: no {', '.join(missing)}: add these parts to --parts")
    if not kept:
        return {}
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").is_file() else {}
    if meta.get("latents") != latents_meta:
        raise SystemExit(f"{out}/meta.json is missing or comes from other latents: compute all the parts")
    if "parts" not in meta["analysis"]:
        return {part: meta["analysis"] for part in kept}
    unrecorded = [part for part in kept if part not in meta["analysis"]["parts"]]
    if unrecorded:
        raise SystemExit(f"{out}/meta.json has no record of {', '.join(unrecorded)}: add these parts to --parts")
    return {part: meta["analysis"]["parts"][part] for part in kept}


def main(argv=None):
    args = parse_args(argv)
    started, folder, out = time.time(), Path(args.latents), Path(args.out)
    latents_meta = json.loads((folder / "meta.json").read_text())
    records = kept_records(out, args.parts, latents_meta)
    data = load(folder)
    labels = data.labels
    out.mkdir(parents=True, exist_ok=True)
    compute = {"quality": lambda: quality(data, args.jobs),
               "similarity": lambda: similarity(data, args.draws),
               "rotation": lambda: rotation(data, args.seeds),
               "baseline": lambda: baseline(labels),
               "held_out_seeds": lambda: held_out_seeds(data, args.jobs, args.held_out_seeds)}
    code = subprocess.run(["git", "-C", str(models.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    analysis = {"windows": len(labels), "dropped_windows": data.dropped, "groups": int(labels["group"].nunique()),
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
