"""analyse.py (issue #525): the parts that a run computes with --parts, and the JSON files of the other parts, which
stay. Stubs replace the load and the parts: these tests read only the files and the records of meta.json. Then the load
of a latents folder that the tests write, the parts on the latent of each model, the frequency baseline of the domain
probe on held-out datasets, and the same probes on random splits of the datasets, on labels with a known answer.

    python3 -m pytest reports/2026-12-21_latent_comparison/scripts
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402

LATENTS_META = {"code": "a commit", "rows": 8}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(*parts): analyse.main on a latents folder that holds only meta.json, --parts ``parts`` (no parts: the
    default). run.computed: the parts that the last run computed. The results go to tmp_path/results."""
    latents = tmp_path / "latents"
    latents.mkdir()
    (latents / "meta.json").write_text(json.dumps(LATENTS_META))
    labels = pd.DataFrame({"group": [0, 0, 1], "series": ["a", "b", "c"], "window_id": ["x", "x", "y"]})
    monkeypatch.setattr(analyse, "load", lambda folder: analyse.Extraction(labels, {}, {}, {}, dropped=2))
    computed = []
    for part in analyse.PARTS:
        monkeypatch.setattr(analyse, part, lambda *args, part=part: computed.append(part) or {"part": part})

    def call(*parts):
        computed.clear()
        analyse.main(["--latents", str(latents), "--out", str(tmp_path / "results")] + ["--parts", *parts] * bool(parts))

    call.computed = computed
    return call


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def test_a_run_computes_all_the_parts_by_default(run, tmp_path):
    run()
    assert run.computed == list(analyse.PARTS)
    meta = read(tmp_path / "results", "meta")
    assert meta["latents"] == LATENTS_META and (meta["analysis"]["windows"], meta["analysis"]["groups"]) == (3, 2)
    assert (meta["analysis"]["series"], meta["analysis"]["distinct_windows"]) == (3, 2)
    assert meta["analysis"]["dropped_windows"] == 2   # the windows with no observed value
    parts = meta["analysis"]["parts"]
    assert list(parts) == list(analyse.PARTS) and parts["rotation"]["seeds"] == 5 and parts["similarity"]["draws"] == 200
    assert parts["baseline"]["feature"] == "frequency" and parts["baseline"]["c_grids"] == parts["quality"]["c_grids"]
    seeds = parts["held_out_seeds"]
    assert (seeds["seeds"], seeds["split"], seeds["feature"]) == (10, "random_half_split", "frequency")
    assert seeds["c_grids"] == parts["quality"]["c_grids"]
    assert parts["baseline"]["feature_probes"] == seeds["feature_probes"] == list(analyse.FREQUENCY_PROBES)
    assert all(isinstance(record["code"], str) and record["seconds"] >= 0 for record in parts.values())
    assert read(tmp_path / "results", "similarity") == {"part": "similarity"}


def test_the_parts_keep_the_files_and_the_records_of_the_other_parts(run, tmp_path):
    results = tmp_path / "results"
    run()
    quality, record = (results / "quality.json").read_bytes(), read(results, "meta")["analysis"]["parts"]["quality"]
    (results / "rotation.json").write_text("{}")
    run("rotation", "similarity")
    assert run.computed == ["similarity", "rotation"]   # in the order of PARTS
    assert (results / "quality.json").read_bytes() == quality and read(results, "rotation") == {"part": "rotation"}
    parts = read(results, "meta")["analysis"]["parts"]
    assert list(parts) == list(analyse.PARTS) and parts["quality"] == record


def test_a_kept_part_gets_the_whole_record_of_a_meta_json_with_no_records_of_parts(run, tmp_path):
    """meta.json before --parts: one record for all the analysis. The record of a kept part is that record."""
    results = tmp_path / "results"
    results.mkdir()
    old = {"windows": 3, "groups": 2, "draws": 200, "seeds": 5, "seconds": 3000}
    (results / "meta.json").write_text(json.dumps({"latents": LATENTS_META, "analysis": old}))
    (results / "quality.json").write_text("{}")
    run("similarity", "rotation", "baseline", "held_out_seeds")
    parts = read(results, "meta")["analysis"]["parts"]
    assert parts["quality"] == old and parts["rotation"]["seeds"] == 5
    assert read(results, "quality") == {}


def test_a_kept_part_with_no_record_stops_the_run(run, tmp_path, monkeypatch):
    """A run on new latents stops after quality: meta.json then holds the new latents and the record of quality only.
    The other JSON files come from the old latents. A run of --parts similarity stops before the load."""
    results = tmp_path / "results"
    run()
    (tmp_path / "latents" / "meta.json").write_text(json.dumps({**LATENTS_META, "code": "new latents"}))

    def stop(*args):
        raise RuntimeError("the run stops")

    monkeypatch.setattr(analyse, "similarity", stop)
    with pytest.raises(RuntimeError, match="the run stops"):
        run()
    meta = read(results, "meta")
    assert run.computed == ["quality"] and list(meta["analysis"]["parts"]) == ["quality"]
    with pytest.raises(SystemExit, match="rotation, baseline, held_out_seeds"):
        run("similarity")
    assert run.computed == [] and read(results, "meta") == meta


def test_a_run_stops_when_a_kept_file_is_missing_or_comes_from_other_latents(run, tmp_path):
    """The check comes before the load and the parts: the run computes nothing and writes nothing."""
    results = tmp_path / "results"
    with pytest.raises(SystemExit, match="quality.json"):
        run("rotation")
    assert run.computed == [] and not results.exists()
    run()
    meta = read(results, "meta")
    meta["latents"]["code"] = "another commit"
    (results / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="other latents"):
        run("rotation")
    assert run.computed == [] and read(results, "meta") == meta


# ----------------------------------------------------------------------------- the load and the latent of each model

STATES = ["first", "latent", f"after the latent, {analyse.models.NO_FORECAST}"]   # the latent is not the last state


def write_latents(folder, labels, seed=0):
    """{file: states}: a latents folder as extract.py writes it, for the windows of ``labels``. The states of each model:
    3 random states of width 4, the latent in the middle (STATES)."""
    rng = np.random.default_rng(seed)
    arrays = {analyse.models.FILES[name]: rng.normal(size=(len(labels), 3, 4)).astype(np.float32)
              for name in analyse.models.MODELS}
    meta = {"states": {name: STATES for name in analyse.models.MODELS},
            "latent": {name: "latent" for name in analyse.models.MODELS}}
    analyse.latents.save_latents(folder, arrays, labels, meta)
    return arrays


def test_the_load_takes_the_latent_by_its_name_and_drops_the_windows_with_no_observed_value(tmp_path):
    """The datasets a and b share only a window with no observed value: one window_id. Kept, this window would join
    them into one dataset group. The load drops it, and the latent is the state that meta.json names."""
    labels = pd.DataFrame({"dataset": ["a", "a", "b", "b"], "series": ["a/1", "a/2", "b/1", "b/2"],
                           "window_id": ["empty", "w1", "empty", "w2"], "observed": [0, 100, 0, 50]})
    arrays = write_latents(tmp_path / "latents", labels)
    data = analyse.load(tmp_path / "latents")
    assert data.dropped == 2 and list(data.labels["series"]) == ["a/2", "b/2"]
    assert data.labels["dataset_group"].nunique() == 2 and data.labels["group"].nunique() == 2
    assert analyse.LM.linked_groups(labels["dataset"], labels["window_id"]).max() == 0   # all the rows: 1 group
    for name in analyse.models.MODELS:
        kept = arrays[analyse.models.FILES[name]][[1, 3]]
        np.testing.assert_array_equal(data.states[name], kept)
        np.testing.assert_array_equal(data.latent(name), kept[:, 1])
        assert (data.names[name], data.latent_names[name]) == (STATES, "latent")


def test_the_load_stops_on_latents_with_no_names_of_states(tmp_path):
    """Latents of an older extract.py: the latent was the last state, and meta.json gives no names."""
    labels = pd.DataFrame({"dataset": ["a"], "series": ["a/1"], "window_id": ["w"], "observed": [10]})
    arrays = {analyse.models.FILES[name]: np.zeros((1, 2, 4), np.float32) for name in analyse.models.MODELS}
    analyse.latents.save_latents(tmp_path / "latents", arrays, labels, {"code": "an older commit"})
    with pytest.raises(SystemExit, match="extract the latents again"):
        analyse.load(tmp_path / "latents")


@pytest.fixture
def extraction(tmp_path):
    """analyse.load of the latents of 60 windows: 3 domains of 2 datasets, each of 5 series of 2 windows. The window
    5 is a copy of the window 4 in another series of the same dataset."""
    rows = [{"domain": domain, "dataset": f"{domain}{k}", "series": f"{domain}{k}/{s}", "observed": 100}
            for domain in "abc" for k in range(2) for s in range(5) for _ in range(2)]
    labels = pd.DataFrame(rows).assign(window_id=[f"w{i}" for i in range(len(rows))])
    labels.loc[5, "window_id"] = "w4"
    write_latents(tmp_path / "latents", labels)
    return analyse.load(tmp_path / "latents")


def test_the_quality_reads_the_latent_and_records_its_name(extraction, monkeypatch):
    """The stubs of the probes and of the LDA views get the latent of each model, not its last state."""
    seen = []

    def lda_scores(z, labels):
        seen.append(z)
        return {}

    monkeypatch.setattr(analyse, "probes", lambda latent, labels, jobs: {name: {"latent": z} for name, z in latent.items()})
    monkeypatch.setattr(analyse, "lda_scores", lda_scores)
    out = analyse.quality(extraction, jobs=1)
    for i, name in enumerate(analyse.models.MODELS):
        z = extraction.latent(name)
        assert (out[name]["layers"], out[name]["latent"], out[name]["width"]) == (STATES, "latent", 4)
        assert out[name]["rankme"] == analyse.LM.rankme(z) and len(out[name]["rankme_layers"]) == 3
        assert out[name]["rankme_layers"][1] == out[name]["rankme"]
        np.testing.assert_array_equal(out[name]["probes"]["latent"], z), np.testing.assert_array_equal(seen[i], z)


def test_the_similarity_and_the_rotation_read_the_latent_and_keep_all_the_states_in_the_maps(extraction):
    out = analyse.similarity(extraction, draws=10)
    a, b = analyse.models.MODELS[:2]
    assert out["pairs"][0]["cka"] == analyse.LM.linear_cka(extraction.latent(a), extraction.latent(b))
    assert out["layers"] == {name: STATES for name in analyse.models.MODELS}
    assert out["latent"] == {name: "latent" for name in analyse.models.MODELS}
    assert len(out["maps"]) == 15 and np.array(out["maps"][1]["cka"]).shape == (3, 3)
    rotation = analyse.rotation(extraction, seeds=1)
    groups, identity = extraction.labels["group"].to_numpy(), extraction.labels["window_id"].to_numpy()
    fit = analyse.LM.rotation_fit(extraction.latent(a), extraction.latent(b), groups, "sphere", 0, identity)
    assert rotation[0]["procrustes"]["cosine"] == fit["procrustes"]["cosine"] and rotation[0]["ridge_alphas"] == [
        fit["ridge_alpha"]]
    centered = [row for row in rotation if row["normalization"] == "centered"]
    assert len(centered) == 20 and all({"r2", "r2_std"} <= set(row["ridge"]) for row in centered)


# ----------------------------------------------------------------------------- the frequency baseline

def domain_labels(frequencies):
    """The labels of 3 domains of 4 datasets, each with 4 series of 6 windows. frequencies(domain, dataset): the
    frequencies of the 6 windows of each series of a dataset. "dataset_group" and "group" as analyse.load gives them.
    The frequencies of a domain must not have equal shares: then each standardized value is 1 or -1, the Ledoit-Wolf
    shrinkage of the LDA probe is 0 and its covariance has no inverse."""
    rows = [{"domain": domain, "frequency": frequencies(domain, f"{domain}{k}")[w], "dataset_group": f"{domain}{k}",
             "group": f"{domain}{k}/{s}"} for domain in "abc" for k in range(4) for s in range(4) for w in range(6)]
    return pd.DataFrame(rows)


def accuracies(out):
    return {name: probe["accuracy"] for name, probe in out["probes"].items()}


def test_a_frequency_that_gives_the_domain_gives_accuracy_1():
    out = analyse.baseline(domain_labels(lambda domain, dataset: {"a": "HHHHDD", "b": "WWWWMM", "c": "QQQQAA"}[domain]))
    assert (out["label"], out["feature"], out["columns"]) == (analyse.HELD_OUT, "frequency", list("ADHMQW"))
    assert (out["classes"], out["dropped"]) == (3, []) and out["chance"] == pytest.approx(1 / 3)
    assert list(out["probes"]) == list(analyse.FREQUENCY_PROBES) and set(accuracies(out).values()) == {1.0}


def test_the_frequency_has_no_knn():
    """On the one-hot code of the frequency, each cosine distance is 0 or 1: the neighbours tie, and the row order
    picks them."""
    assert list(analyse.FREQUENCY_PROBES) == [name for name in analyse.LM.PROBES if name != "knn"]


def test_a_frequency_with_no_information_on_the_domain_gives_chance():
    """Each domain has the 3 frequencies in the same shares: a prediction from the frequency alone gets each class
    right at the same rate, which is the chance level."""
    out = analyse.baseline(domain_labels(lambda domain, dataset: "HHHDDW"))
    assert out["dropped"] == [] and accuracies(out) == {name: pytest.approx(1 / 3) for name in analyse.FREQUENCY_PROBES}


def test_the_baseline_holds_out_whole_datasets():
    """Each dataset has frequencies of its own. On held-out datasets the fit saw none of their frequencies: each probe
    gives one class to all the windows, the chance level. A split by series sees the frequencies of most held-out
    windows."""
    labels = domain_labels(lambda domain, dataset: [f"{dataset}x"] * 4 + [f"{dataset}y"] * 2)
    out = analyse.baseline(labels)
    assert out["dropped"] == [] and accuracies(out) == {name: pytest.approx(1 / 3) for name in analyse.FREQUENCY_PROBES}
    code = pd.get_dummies(labels["frequency"], dtype=float).to_numpy()
    by_series = analyse.LM.probe_scores(code, labels["domain"].to_numpy(), labels["group"].to_numpy(), k=analyse.K)
    assert min(accuracies(by_series).values()) > 0.8


# ----------------------------------------------------------------------------- the random splits of the datasets

def seed_extraction(labels):
    """The Extraction of the windows of ``labels``: for each model, one state of width 4, its latent. Noise, and in the
    latent of the first model a one-hot code of the domain, 10 times larger than the noise."""
    rng = np.random.default_rng(0)
    states = {name: rng.normal(size=(len(labels), 1, 4)) for name in analyse.models.MODELS}
    states[analyse.models.MODELS[0]][:, 0, :3] += 10 * pd.get_dummies(labels["domain"], dtype=float).to_numpy()
    names = {name: ["latent"] for name in analyse.models.MODELS}
    return analyse.Extraction(labels, states, names, {name: "latent" for name in analyse.models.MODELS}, 0)


def test_the_held_out_seeds_compare_each_latent_with_the_frequency_on_the_same_splits():
    """The frequency has no information on the domain: each probe gives chance (1/3) on each split. The first latent
    gives the domain: accuracy 1 on each split, thus 2/3 more than the frequency on each split. The frequency has no
    kNN: the kNN of a latent gets no difference."""
    labels = domain_labels(lambda domain, dataset: "HHHDDW")
    out = analyse.held_out_seeds(seed_extraction(labels), jobs=2, seeds=3)
    assert (out["label"], out["seeds"], out["kept_seeds"]) == (analyse.HELD_OUT, 3, [0, 1, 2])
    assert list(out["fits"]) == [*analyse.models.MODELS, analyse.FREQUENCY]
    for seed in range(3):   # one split for each seed: the same test windows for each feature
        assert len({json.dumps({k: fit[k] for k in ("classes", "dropped", "windows")})
                    for fit in (fits[seed] for fits in out["fits"].values())}) == 1
    assert all(list(fit["probes"]) == list(analyse.FREQUENCY_PROBES) for fit in out["fits"][analyse.FREQUENCY])
    assert list(out["summary"][analyse.FREQUENCY]) == list(analyse.FREQUENCY_PROBES)
    for probe in analyse.FREQUENCY_PROBES:
        assert out["summary"][analyse.FREQUENCY][probe] == pytest.approx({"accuracy": 1 / 3, "accuracy_std": 0})
        assert out["summary"][analyse.models.MODELS[0]][probe] == pytest.approx(
            {"accuracy": 1, "accuracy_std": 0, "difference": 2 / 3, "difference_std": 0, "seeds_above": 3})
    assert out["summary"][analyse.models.MODELS[0]]["knn"] == pytest.approx({"accuracy": 1, "accuracy_std": 0})


def test_the_held_out_seeds_skip_the_splits_with_fewer_than_2_classes():
    """One dataset for each domain, as in run.sh --smoke: no domain has datasets on both sides."""
    labels = domain_labels(lambda domain, dataset: "HHHDDW").assign(dataset_group=lambda t: t["domain"])
    out = analyse.held_out_seeds(seed_extraction(labels), jobs=1, seeds=2)
    assert (out["kept_seeds"], out["summary"]) == ([], {})
    assert all("skipped" in fit for fits in out["fits"].values() for fit in fits)


def probe_fits(accuracy, probes=analyse.LM.PROBES):
    """The ``probes`` of probe_scores, each with the accuracy ``accuracy``."""
    return {"probes": {probe: {"accuracy": accuracy} for probe in probes}}


def test_the_seed_summary_counts_only_the_seeds_above_the_frequency():
    """Seeds 0 and 2: the model gets 0.5 and 0.3, the frequency 0.4 and 0.3. The differences 0.1 and 0: one seed above
    0. The summary skips seed 1. The standard deviations divide by the count of the seeds, as in rotation.json. The
    frequency has no kNN: the kNN of the model gets no difference and no seeds_above."""
    skipped, frequency = {"skipped": "fewer than 2 classes stay"}, analyse.FREQUENCY_PROBES
    fits = {"model": [probe_fits(0.5), skipped, probe_fits(0.3)],
            analyse.FREQUENCY: [probe_fits(0.4, frequency), skipped, probe_fits(0.3, frequency)]}
    out = analyse.seed_summary(fits, [0, 2])
    assert out[analyse.FREQUENCY] == {probe: pytest.approx({"accuracy": 0.35, "accuracy_std": 0.05})
                                      for probe in frequency}
    assert out["model"] == {**{probe: pytest.approx({"accuracy": 0.4, "accuracy_std": 0.1, "difference": 0.05,
                                                     "difference_std": 0.05, "seeds_above": 1}) for probe in frequency},
                            "knn": pytest.approx({"accuracy": 0.4, "accuracy_std": 0.1})}
    assert list(out["model"]) == list(analyse.LM.PROBES) and analyse.seed_summary(fits, []) == {}
