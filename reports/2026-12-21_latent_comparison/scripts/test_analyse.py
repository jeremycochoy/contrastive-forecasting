"""analyse.py (issue #525): the parts that a run computes with --parts, and the JSON files of the other parts, which
stay. Stubs replace the load and the parts: these tests read only the files and the records of meta.json. Then the
frequency baseline of the domain probe on held-out datasets, and the same probes on random splits of the datasets, on
labels with a known answer.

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
    monkeypatch.setattr(analyse, "load", lambda folder: (labels, {}))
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
    parts = meta["analysis"]["parts"]
    assert list(parts) == list(analyse.PARTS) and parts["rotation"]["seeds"] == 5 and parts["similarity"]["draws"] == 200
    assert parts["baseline"]["feature"] == "frequency" and parts["baseline"]["c_grids"] == parts["quality"]["c_grids"]
    seeds = parts["held_out_seeds"]
    assert (seeds["seeds"], seeds["split"], seeds["feature"]) == (10, "random_half_split", "frequency")
    assert seeds["c_grids"] == parts["quality"]["c_grids"]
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
    assert set(out["probes"]) == set(analyse.LM.PROBES) and set(accuracies(out).values()) == {1.0}


def test_a_frequency_with_no_information_on_the_domain_gives_chance():
    """Each domain has the 3 frequencies in the same shares: a prediction from the frequency alone gets each class
    right at the same rate, which is the chance level."""
    out = analyse.baseline(domain_labels(lambda domain, dataset: "HHHDDW"))
    assert out["dropped"] == [] and accuracies(out) == {name: pytest.approx(1 / 3) for name in analyse.LM.PROBES}


def test_the_baseline_holds_out_whole_datasets():
    """Each dataset has frequencies of its own. On held-out datasets the fit saw none of their frequencies: each probe
    gives one class to all the windows, the chance level. A split by series sees the frequencies of most held-out
    windows."""
    labels = domain_labels(lambda domain, dataset: [f"{dataset}x"] * 4 + [f"{dataset}y"] * 2)
    out = analyse.baseline(labels)
    assert out["dropped"] == [] and accuracies(out) == {name: pytest.approx(1 / 3) for name in analyse.LM.PROBES}
    code = pd.get_dummies(labels["frequency"], dtype=float).to_numpy()
    by_series = analyse.LM.probe_scores(code, labels["domain"].to_numpy(), labels["group"].to_numpy(), k=analyse.K)
    assert min(accuracies(by_series).values()) > 0.8


# ----------------------------------------------------------------------------- the random splits of the datasets

def seed_states(labels):
    """{model: states [windows, 2 layers, width 4]}: noise, and in the last state of the first model a one-hot code of
    the domain, 10 times larger than the noise."""
    rng = np.random.default_rng(0)
    states = {name: rng.normal(size=(len(labels), 2, 4)) for name in analyse.models.MODELS}
    states[analyse.models.MODELS[0]][:, -1, :3] += 10 * pd.get_dummies(labels["domain"], dtype=float).to_numpy()
    return states


def test_the_held_out_seeds_compare_each_latent_with_the_frequency_on_the_same_splits():
    """The frequency has no information on the domain: each probe gives chance (1/3) on each split. The first latent
    gives the domain: accuracy 1 on each split, thus 2/3 more than the frequency on each split."""
    labels = domain_labels(lambda domain, dataset: "HHHDDW")
    out = analyse.held_out_seeds(seed_states(labels), labels, jobs=2, seeds=3)
    assert (out["label"], out["seeds"], out["kept_seeds"]) == (analyse.HELD_OUT, 3, [0, 1, 2])
    assert list(out["fits"]) == [*analyse.models.MODELS, analyse.FREQUENCY]
    for seed in range(3):   # one split for each seed: the same test windows for each feature
        assert len({json.dumps({k: fit[k] for k in ("classes", "dropped", "windows")})
                    for fit in (fits[seed] for fits in out["fits"].values())}) == 1
    for probe in analyse.LM.PROBES:
        assert out["summary"][analyse.FREQUENCY][probe] == pytest.approx({"accuracy": 1 / 3, "accuracy_std": 0})
        assert out["summary"][analyse.models.MODELS[0]][probe] == pytest.approx(
            {"accuracy": 1, "accuracy_std": 0, "difference": 2 / 3, "difference_std": 0, "seeds_above": 3})


def test_the_held_out_seeds_skip_the_splits_with_fewer_than_2_classes():
    """One dataset for each domain, as in run.sh --smoke: no domain has datasets on both sides."""
    labels = domain_labels(lambda domain, dataset: "HHHDDW").assign(dataset_group=lambda t: t["domain"])
    out = analyse.held_out_seeds(seed_states(labels), labels, jobs=1, seeds=2)
    assert (out["kept_seeds"], out["summary"]) == ([], {})
    assert all("skipped" in fit for fits in out["fits"].values() for fit in fits)


def probe_fits(accuracy):
    """The probes of probe_scores, each with the accuracy ``accuracy``."""
    return {"probes": {probe: {"accuracy": accuracy} for probe in analyse.LM.PROBES}}


def test_the_seed_summary_counts_only_the_seeds_above_the_frequency():
    """Seeds 0 and 2: the model gets 0.5 and 0.3, the frequency 0.4 and 0.3. The differences 0.1 and 0: one seed above
    0. Seed 1 is skipped. The standard deviations divide by the count of the seeds, as in rotation.json."""
    skipped = {"skipped": "fewer than 2 classes stay"}
    fits = {"model": [probe_fits(0.5), skipped, probe_fits(0.3)],
            analyse.FREQUENCY: [probe_fits(0.4), skipped, probe_fits(0.3)]}
    out = analyse.seed_summary(fits, [0, 2])
    assert out[analyse.FREQUENCY] == {probe: pytest.approx({"accuracy": 0.35, "accuracy_std": 0.05})
                                      for probe in analyse.LM.PROBES}
    assert out["model"] == {probe: pytest.approx({"accuracy": 0.4, "accuracy_std": 0.1, "difference": 0.05,
                                                  "difference_std": 0.05, "seeds_above": 1})
                            for probe in analyse.LM.PROBES}
    assert analyse.seed_summary(fits, []) == {}
