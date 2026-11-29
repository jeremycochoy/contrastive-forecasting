"""#489: the score table and the figures of the run
(reports/2026-11-29_dark_green_timestral_data/scripts: score_table.py, plot_scores.py and
data_check.py). The tests make their result rows from the seasonal naive of the repository.
"""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT = REPO_ROOT / "reports" / "2026-11-29_dark_green_timestral_data"
RUN = "g166b_w320e6f6_timestral_mix"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_489", REPORT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


st = load("score_table")


def write_result(ff, run, k, mase, crps, score=None):
    """The result rows of a stop: each configuration at ``mase`` and ``crps`` times the naive."""
    tag = f"{run}_bb{k}k_h30k_control"
    folder = ff / "heads" / "eval" / tag / "gift"
    folder.mkdir(parents=True)
    rows = [{"dataset": name, st.GM.MASE: mase * float(row[st.GM.MASE]),
             st.GM.CRPS: crps * float(row[st.GM.CRPS])}
            for name, row in st.GM.naive_rows().items()]
    with open(folder / "all_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ff / "results").mkdir(exist_ok=True)
    (ff / "results" / f"score_{tag}.txt").write_text(f"{mase if score is None else score:.4f}\n")


@pytest.fixture
def ff(tmp_path):
    """The score folder of the run: 2 stops of the training, 1 of the cooldown."""
    folder = tmp_path / "ff"
    write_result(folder, RUN, 75, 0.95, 0.67)
    write_result(folder, RUN, 166, 0.92, 0.65)
    write_result(folder, RUN + "_cd125to1em6", 166, 0.91, 0.64)
    return folder


def series_of(lines):
    return {(line["series"], line["stop_k"]): line for line in lines}


# ── The score table ──────────────────────────────────────────────────────────

def test_the_table_holds_the_run_and_the_dark_green_trainings(ff):
    lines = series_of(st.table(ff))
    assert lines[("Timestral data", 75)]["gm_mase"] == pytest.approx(0.95, abs=1e-6)
    assert lines[("Timestral data", 75)]["gm_crps"] == pytest.approx(0.67, abs=1e-6)
    assert lines[("Timestral data", 75)]["configs"] == 97
    assert lines[("Timestral data, cooldown", 166)]["gm_mase"] == pytest.approx(0.91, abs=1e-6)
    # The scores of the card: 0.9303 and 0.9299, and the cooldowns 0.9296 and 0.9324.
    for series, score in (("Dark green, seed 1", 0.9303), ("Dark green, seed 2", 0.9299),
                          ("Dark green, cooldown 1", 0.9296),
                          ("Dark green, cooldown 2", 0.9324)):
        assert round(lines[(series, 166)]["gm_mase"], 4) == score


def test_the_table_works_before_the_first_score(tmp_path):
    assert {line["series"] for line in st.table(tmp_path / "none")} == {
        series for series in st.DARK_GREEN.values()}


def test_a_score_file_with_another_score_stops_the_table(tmp_path):
    write_result(tmp_path, RUN, 75, 0.95, 0.67, score=0.9600)
    with pytest.raises(SystemExit, match="75k"):
        st.table(tmp_path)


def test_a_stop_with_less_than_97_configurations_stops_the_table(tmp_path):
    write_result(tmp_path, RUN, 75, 0.95, 0.67)
    path = next(tmp_path.rglob("all_results.csv"))
    path.write_text("\n".join(path.read_text().splitlines()[:50]) + "\n")
    with pytest.raises(SystemExit, match="97"):
        st.table(tmp_path)


def test_the_comparison_gives_the_gap_to_the_mean_of_the_2_trainings(ff):
    lines = {row["stop_k"]: row for row in st.comparison(st.table(ff), "gm_mase")}
    row = lines[166]
    mean = (row["seed_1"] + row["seed_2"]) / 2
    assert row["run"] == pytest.approx(0.92, abs=1e-6)
    assert row["gap"] == pytest.approx(0.92 - mean, abs=1e-6)
    assert row["below_both"] and not row["above_both"]
    assert lines[75]["run"] == pytest.approx(0.95, abs=1e-6) and lines[75]["above_both"]
    assert sorted(lines) == [75, 166]


def test_the_noise_is_the_largest_gap_of_the_2_trainings_from_50k(ff):
    """The values of #482: 0.0189 GM-MASE and 0.0132 GM-CRPS."""
    lines = st.table(ff)
    assert round(st.noise(lines, "gm_mase"), 4) == 0.0189
    assert round(st.noise(lines, "gm_crps"), 4) == 0.0132


def test_the_command_writes_the_table_and_prints_the_gaps(ff, tmp_path, capsys):
    st.main(["--ff", str(ff), "--out", str(tmp_path / "report")])
    with open(tmp_path / "report" / "results" / "scores.csv") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["series", "run", "stop_k", "gm_mase", "gm_crps", "configs"]
    assert ("Timestral data", "166") in {(r["series"], r["stop_k"]) for r in rows}
    out = capsys.readouterr().out
    assert "| 166k |" in out and "GM-MASE" in out and "GM-CRPS" in out


# ── The figure ───────────────────────────────────────────────────────────────

def test_the_figure_draws_with_and_with_no_run_score(ff, tmp_path):
    ps = load("plot_scores")
    for name, folder in (("with", ff), ("none", tmp_path / "none")):
        out = tmp_path / name
        st.main(["--ff", str(folder), "--out", str(out)])
        ps.main(["--table", str(out / "results" / "scores.csv"), "--out", str(out)])
        assert (out / "plots" / "scores.png").stat().st_size > 10_000


def test_each_cooldown_starts_at_the_125k_score_of_its_training(ff):
    ps = load("plot_scores")
    write_result(ff, RUN, 125, 0.93, 0.66)
    curves = ps.curves(st.table(ff), "gm_mase")
    assert curves["Timestral data, cooldown"] == pytest.approx({125: 0.93, 166: 0.91}, abs=1e-6)
    assert curves["Dark green, cooldown 1"][125] == curves["Dark green, seed 1"][125]
    assert min(curves["Timestral data"]) == 75


# ── The data check ───────────────────────────────────────────────────────────

def test_the_data_check_draws_a_batch_of_the_loader(tmp_path):
    """On the corpus of the #419 tests: no read of the Hub."""
    from tests.test_419_gift_pretrain import build_corpus, write_index
    (tmp_path / "corpus").mkdir()
    root, index, _ = build_corpus(tmp_path / "corpus")
    out = tmp_path / "data_check.png"
    r = subprocess.run(
        [sys.executable, str(REPORT / "scripts" / "data_check.py"), "--root", str(root),
         "--index", str(write_index(tmp_path, index)), "--out", str(out)],
        capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.stat().st_size > 50_000
    assert "204 real, 26 composite, 26 crossfade rows of 1024 values" in r.stdout
