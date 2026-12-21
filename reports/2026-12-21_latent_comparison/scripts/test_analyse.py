"""analyse.py --parts (issue #525): the parts that a run computes, and the JSON files of the other parts, which stay.
Stubs replace the load and the 3 parts: the tests read only the files and the records of meta.json.

    python3 -m pytest reports/2026-12-21_latent_comparison/scripts
"""
import json
import sys
from pathlib import Path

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
    monkeypatch.setattr(analyse, "load", lambda folder: (pd.DataFrame({"group": [0, 0, 1]}), {}))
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
    parts = meta["analysis"]["parts"]
    assert list(parts) == list(analyse.PARTS) and parts["rotation"]["seeds"] == 5 and parts["similarity"]["draws"] == 200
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
    run("similarity", "rotation")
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
