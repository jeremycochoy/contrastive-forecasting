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
    assert row["side"] == "below both"
    assert lines[75]["run"] == pytest.approx(0.95, abs=1e-6)
    assert lines[75]["side"] == "above both"
    assert sorted(lines) == [75, 166]


# ── The decision rule (issue comment 7258098867, before the first score) ──────

def test_the_noise_of_the_rule_is_the_noise_of_482(ff):
    """The largest gap of the 2 dark green trainings at a stop from 50k on."""
    lines = st.table(ff)
    for metric, noise in (("gm_mase", 0.0189), ("gm_crps", 0.0132)):
        one, two = (st.values(lines, f"Dark green, seed {i}", metric) for i in (1, 2))
        gaps = [abs(one[k] - two[k]) for k in one if k in two and k >= 50]
        assert st.NOISE[metric] == noise == round(max(gaps), 4)


@pytest.mark.parametrize("metric, k, threshold", [
    ("gm_mase", 50, 0.9547), ("gm_mase", 75, 0.9555),
    ("gm_crps", 50, 0.6743), ("gm_crps", 75, 0.6779)])
def test_the_thresholds_are_those_of_the_rule(metric, k, threshold):
    assert st.threshold(st.dark_green_lines(), metric, k) == threshold


def scored(tmp_path, **scores):
    """The lines of a run with these scores: k50=(GM-MASE, GM-CRPS), ..."""
    for name, (mase, crps) in scores.items():
        write_result(tmp_path, RUN, int(name[1:]), mase, crps)
    return st.table(tmp_path)


WORSE, EQUAL = (0.97, 0.69), (0.93, 0.66)
# At both stops of the 75k gate: the GM-MASE only, or the GM-CRPS only, is above its threshold.
MASE_ONLY, CRPS_ONLY = (0.97, 0.66), (0.93, 0.69)


@pytest.mark.parametrize("at_50, at_75, verdict", [
    (WORSE, WORSE, "stop the run"),
    (EQUAL, EQUAL, "continue to 166k"),
    (WORSE, EQUAL, "continue to 166k"),          # one stop at or under the threshold
    (EQUAL, WORSE, "continue to 166k"),
    (MASE_ONLY, MASE_ONLY, "continue to 166k"),  # one metric only
    (CRPS_ONLY, CRPS_ONLY, "continue to 166k"),
    ((0.9547, 0.6743), (0.9555, 0.6779), "continue to 166k"),    # the thresholds
    ((0.9548, 0.6744), (0.9556, 0.6780), "stop the run")])
def test_the_rule_at_75k(tmp_path, at_50, at_75, verdict):
    lines = scored(tmp_path, k10=WORSE, k25=WORSE, k50=at_50, k75=at_75)
    assert st.decision(lines, 75) == verdict


def test_the_rule_at_75k_does_not_read_10k_and_25k(tmp_path):
    assert st.decision(scored(tmp_path, k10=EQUAL, k25=EQUAL, k50=WORSE, k75=WORSE),
                       75) == "stop the run"


def test_a_stop_with_no_score_gives_no_decision(tmp_path):
    lines = scored(tmp_path, k50=WORSE)
    assert st.decision(lines, 75) is None and st.decision(lines, 166) is None


ALL_STOPS = ("k50", "k75", "k100", "k125", "k150", "k166")


@pytest.mark.parametrize("better, verdict", [
    ((), "no cooldown"), (("k50",), "make the cooldown"), (("k166",), "make the cooldown")])
def test_the_rule_at_166k_reads_each_stop_from_50k(tmp_path, better, verdict):
    scores = {k: EQUAL if k in better else (0.98, 0.70) for k in ALL_STOPS}
    assert st.decision(scored(tmp_path, **scores), 166) == verdict


BETTER = (0.90, 0.63)  # under the mean of the 2 trainings minus the noise at each stop from 50k


@pytest.mark.parametrize("beyond, expected", [
    (ALL_STOPS, ("better", [50, 75, 100, 125, 150, 166], [])),
    (ALL_STOPS[1:], ("no clear difference", [75, 100, 125, 150, 166], [])),
    ((), ("no clear difference", [], []))])
def test_the_verdict_of_482_needs_each_stop_from_50k(tmp_path, beyond, expected):
    lines = scored(tmp_path, **{k: BETTER if k in beyond else EQUAL for k in ALL_STOPS})
    assert st.verdict_482(lines, "gm_mase") == expected


def test_the_verdict_of_482_is_worse_with_each_stop_above_the_threshold(tmp_path):
    lines = scored(tmp_path, **{k: (0.98, 0.70) for k in ALL_STOPS})
    assert st.verdict_482(lines, "gm_crps") == ("worse", [], [50, 75, 100, 125, 150, 166])


def test_the_floor_mirrors_the_threshold(tmp_path):
    lines = scored(tmp_path, k50=EQUAL)
    for metric, _ in st.METRICS:
        noise = 2 * st.NOISE[metric]
        assert st.threshold(lines, metric, 50) - st.floor(lines, metric, 50) == pytest.approx(noise)


def test_the_verdict_of_482_waits_for_each_stop_from_50k(tmp_path):
    assert st.verdict_482(scored(tmp_path, k50=BETTER, k75=BETTER), "gm_mase") is None


COOLDOWN = RUN + "_cd125to1em6"
# The scores of the cooldown of the run at 140k, 150k and 166k (GM-MASE, GM-CRPS).
COOLDOWN_SCORES = {140: (0.9174, 0.6535), 150: (0.9210, 0.6550), 166: (0.9131, 0.6482)}


def cooled(tmp_path, scores):
    """The lines of a cooldown of the run with these scores: {stop: (GM-MASE, GM-CRPS)}."""
    for k, (mase, crps) in scores.items():
        write_result(tmp_path, COOLDOWN, k, mase, crps)
    return st.table(tmp_path)


def test_the_verdict_of_the_cooldown_reads_the_2_dark_green_cooldowns(tmp_path):
    lines = cooled(tmp_path, COOLDOWN_SCORES)
    assert st.verdict_cooldown(lines, "gm_mase") == ("no clear difference", [], [])
    # GM-CRPS at 166k: 0.6482 under 0.6500, the mean of 0.6636 and 0.6627 minus 0.0132.
    assert st.verdict_cooldown(lines, "gm_crps") == ("no clear difference", [166], [])


@pytest.mark.parametrize("scores, word", [((0.90, 0.63), "better"), ((0.96, 0.69), "worse")])
def test_the_verdict_of_the_cooldown_needs_each_of_its_3_stops(tmp_path, scores, word):
    lines = cooled(tmp_path, {k: scores for k in (140, 150, 166)})
    stops = [140, 150, 166]
    for metric, _ in st.METRICS:
        assert st.verdict_cooldown(lines, metric) == (
            (word, stops, []) if word == "better" else (word, [], stops))


def test_the_verdict_of_the_cooldown_waits_for_each_of_its_stops(tmp_path):
    lines = cooled(tmp_path, {140: (0.90, 0.63), 150: (0.90, 0.63)})
    assert st.verdict_cooldown(lines, "gm_mase") is None


def test_the_command_prints_the_verdict_of_the_cooldown(tmp_path, capsys):
    cooled(tmp_path / "ff", COOLDOWN_SCORES)
    st.main(["--ff", str(tmp_path / "ff"), "--out", str(tmp_path / "report")])
    out = capsys.readouterr().out
    assert "Verdict of the cooldown with the same rule" in out
    assert ("GM-CRPS: no clear difference. Under the mean minus the noise at 1 of 3 stops "
            "(166k), above the mean plus the noise at 0 of 3 (no stop). Gaps to their mean: "
            "140k -0.0074, 150k -0.0096, 166k -0.0150") in out
    assert "GM-MASE: a stop from 50k on has no score" in out


def test_the_command_prints_the_verdict_of_482(tmp_path, capsys):
    for name in ALL_STOPS:
        write_result(tmp_path / "ff", RUN, int(name[1:]), *(BETTER if name != "k50" else EQUAL))
    st.main(["--ff", str(tmp_path / "ff"), "--out", str(tmp_path / "report")])
    out = capsys.readouterr().out
    assert ("GM-MASE: no clear difference. Under the mean minus the noise at 5 of 6 stops "
            "(75k, 100k, 125k, 150k, 166k), above the mean plus the noise at 0 of 6 (no stop)") in out


def test_the_command_prints_the_rule_and_the_plain_reading(tmp_path, capsys):
    for name, (mase, crps) in dict(k50=WORSE, k75=WORSE).items():
        write_result(tmp_path / "ff", RUN, int(name[1:]), mase, crps)
    st.main(["--ff", str(tmp_path / "ff"), "--out", str(tmp_path / "report")])
    out = capsys.readouterr().out
    assert "Rule at 75k: stop the run" in out and "Rule at 166k: no decision yet" in out
    assert "GM-MASE: worse (50k 0.9700 above 0.9547, 75k 0.9700 above 0.9555)" in out
    assert "Information only: 4 of 4 scores are above both dark green seeds" in out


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
    out = tmp_path / "plots"
    r = subprocess.run(
        [sys.executable, str(REPORT / "scripts" / "data_check.py"), "--root", str(root),
         "--index", str(write_index(tmp_path, index)), "--batches", "2", "--out", str(out)],
        capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert {f.name for f in out.iterdir()} == {"data_check.png", "data_check_zoom.png"}
    assert all(f.stat().st_size > 50_000 for f in out.iterdir())
    assert "204 real, 26 composite, 26 crossfade rows of 1024 values" in r.stdout
    assert "real: 408 rows of 2 batches" in r.stdout
    assert "composite: 52 rows of 2 batches, 0.00% are all 0, 0.00% start with a 0" in r.stdout


def test_the_shares_count_the_rows_of_0_and_the_rows_that_start_with_0():
    import torch
    dc = load("data_check")
    x = torch.ones(256, 8, 1)
    x[:51, :3] = 0                       # 51 of 204 real rows start with zeros
    x[230:243] = 0                       # 13 of 26 crossfade rows are all 0
    shares = dc.zero_shares([(x, None, None)] * 2)
    assert shares["real"] == (408, 0.0, 0.25)
    assert shares["composite"] == (52, 0.0, 0.0)
    assert shares["crossfade"] == (52, 0.5, 0.5)
