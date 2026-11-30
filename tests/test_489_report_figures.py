"""#489: the report figures of the run (reports/2026-11-29_dark_green_timestral_data/scripts:
radar.py, loss_composition.py and certainty.py). The tests make their result rows from the
seasonal naive of the repository, and small losses CSVs.
"""
import csv
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT = REPO_ROOT / "reports" / "2026-11-29_dark_green_timestral_data"
RUN = "g166b_w320e6f6_timestral_mix"
STOPS = [10, 25, 50, 75, 100, 125, 150, 166]


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_489", REPORT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


radar = load("radar")
certainty = load("certainty")
composition = load("loss_composition")


def naive_rows():
    with open(REPO_ROOT / "paper" / "data" / "gift_eval" / "seasonal_naive.csv") as f:
        return list(csv.DictReader(f))


def write_results(path, ratio):
    """The result rows of one stop: each configuration at ``ratio`` times the naive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"dataset": r["dataset"], "domain": r["domain"],
             certainty.GM.MASE: ratio * float(r[certainty.GM.MASE]),
             certainty.GM.CRPS: ratio * float(r[certainty.GM.CRPS])} for r in naive_rows()]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def folders(tmp_path):
    """The eval folders of the 2 dark green trainings and the per-config folder of the run."""
    seed1 = tmp_path / "s1_bb{k}k" / "gift" / "all_results.csv"
    seed2 = tmp_path / "s2_bb{k}k" / "gift" / "all_results.csv"
    per_config = tmp_path / "per_config"
    for k in STOPS:
        write_results(Path(str(seed1).format(k=k)), 0.95)
        write_results(Path(str(seed2).format(k=k)), 0.97)
        write_results(per_config / f"{RUN}_bb{k}k.csv", 0.90 if k == 75 else 0.92)
    return seed1.parent.parent, seed2.parent.parent, per_config


# ── The radars ───────────────────────────────────────────────────────────────

def test_the_radars_draw_the_run_and_the_2_trainings(folders, tmp_path):
    seed1, seed2, per_config = folders
    radar.main(["--seed1", str(seed1), "--seed2", str(seed2), "--per-config", str(per_config),
                "--out", str(tmp_path / "report")])
    assert (tmp_path / "report" / "plots" / "radar_domains.png").is_file()
    assert (tmp_path / "report" / "plots" / "radar_166k.png").is_file()
    # No per-config file of the cooldown: no cooldown radar.
    assert not (tmp_path / "report" / "plots" / "radar_cooldown_166k.png").is_file()


def test_the_cooldown_radar_draws_the_3_cooldowns(folders, tmp_path):
    seed1, seed2, per_config = folders
    cd1 = tmp_path / "cd1_bb{k}k" / "gift" / "all_results.csv"
    cd2 = tmp_path / "cd2_bb{k}k" / "gift" / "all_results.csv"
    write_results(Path(str(cd1).format(k=166)), 0.95)
    write_results(Path(str(cd2).format(k=166)), 0.97)
    write_results(per_config / f"{radar.CD_RUN}_bb166k.csv", 0.91)
    radar.main(["--seed1", str(seed1), "--seed2", str(seed2), "--per-config", str(per_config),
                "--cd1", str(cd1.parent.parent), "--cd2", str(cd2.parent.parent),
                "--out", str(tmp_path / "report")])
    assert (tmp_path / "report" / "plots" / "radar_cooldown_166k.png").is_file()
    text = (tmp_path / "report" / "results" / "radar_cooldown_166k.txt").read_text()
    assert "Dark green, cooldown 1, Dark green, cooldown 2, Timestral data, cooldown" in text
    # The cooldown of the run is at 0.91 of the naive, the references at 0.95 and 0.97.
    assert "ett1\t0.9500\t0.9700\t0.9100\tbelow both" in text


def test_the_domain_values_of_each_stop_go_to_a_text_file(folders, tmp_path):
    seed1, seed2, per_config = folders
    radar.main(["--seed1", str(seed1), "--seed2", str(seed2), "--per-config", str(per_config),
                "--out", str(tmp_path / "report")])
    text = (tmp_path / "report" / "results" / "radar_domains.txt").read_text()
    for k in STOPS:
        assert f"## GM-Relative MASE per domain at {k}k steps" in text
    # The run is at 0.90 of the naive at 75k, the trainings at 0.95 and 0.97.
    assert "Energy\t0.9500\t0.9700\t0.9000\tbelow both" in text
    # The run is below both trainings at each of the 7 domains of each of the 8 stops.
    assert text.count("below both") == 7 * len(STOPS)


def test_a_stop_with_other_than_97_configurations_stops_the_radar(folders, tmp_path):
    seed1, seed2, per_config = folders
    path = per_config / f"{RUN}_bb166k.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:-1])
    with pytest.raises(SystemExit, match="96 configurations"):
        radar.main(["--seed1", str(seed1), "--seed2", str(seed2),
                    "--per-config", str(per_config), "--out", str(tmp_path / "report")])


def test_the_groups_give_the_geometric_mean_over_the_naive():
    naive = {"a/1": (2.0, "X"), "a/2": (8.0, "X"), "b/1": (1.0, "Y")}
    rows = {"a/1": (1.0, "X"), "a/2": (16.0, "X"), "b/1": (3.0, "Y")}
    by_dataset = radar.groups(rows, naive, radar.dataset_of)
    assert by_dataset == {"a": pytest.approx(1.0), "b": pytest.approx(3.0)}
    assert radar.groups(rows, naive, radar.domain_of)["X"] == pytest.approx(1.0)


# ── The certainty ────────────────────────────────────────────────────────────

def test_the_certainty_of_a_better_run_is_low(folders, tmp_path, capsys):
    seed1, seed2, per_config = folders
    certainty.main(["--seed1", str(seed1 / "gift" / "all_results.csv"),
                    "--seed2", str(seed2 / "gift" / "all_results.csv"),
                    "--per-config", str(per_config), "--out", str(tmp_path / "report"),
                    "--draws", "200"])
    with open(tmp_path / "report" / "results" / "certainty.csv") as f:
        lines = {(r["metric"], r["name"]): r for r in csv.DictReader(f)}
    run = lines[("gm_mase", "Timestral data")]
    # The run is at 0.92 of the naive at each configuration, the trainings at 0.95 and 0.97.
    assert run["best_stop_k"] == "75"
    assert float(run["at_166k"]) == pytest.approx(0.92)
    assert float(run["at_best"]) == pytest.approx(0.90)
    assert float(run["gap_166k"]) == pytest.approx(0.92 - 0.96)
    assert float(run["certainty_166k"]) == 0.0
    assert float(run["certainty_best"]) == 0.0
    seed2_line = lines[("gm_crps", "Dark green, seed 2")]
    assert float(seed2_line["certainty_166k"]) == 1.0
    assert "23 datasets" in capsys.readouterr().out


def test_the_m4_sets_are_one_dataset():
    assert certainty.dataset("m4_hourly/H/short") == "m4"
    assert certainty.dataset("ett1/15T/short") == "ett1"


def test_the_percent_has_one_decimal_only_at_the_ends():
    assert certainty.percent(0.5) == "50 %"
    assert certainty.percent(0.969) == "96.9 %"
    assert certainty.percent(0.9995) == ">99.9 %"
    assert certainty.percent(0.0001) == "<0.1 %"


# ── The loss composition ─────────────────────────────────────────────────────

def write_losses(folder, run, steps, leg=""):
    folder.mkdir(parents=True, exist_ok=True)
    names = ["step", "loss", "l_align", "sigreg_e", "sigreg_h", "l_rep", "rep_w"]
    with open(folder / f"{run}{leg}_losses.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for step in steps:
            writer.writerow(dict(step=step, loss=20.0, l_align=0.5, sigreg_e=1.0,
                                 sigreg_h=0.5, l_rep=10.0, rep_w=0.1))


@pytest.fixture
def ckpts(tmp_path):
    """The ckpt folders: the run and the 2 trainings to 166k, the cooldown to 150k."""
    folders = {name: tmp_path / name / "ckpt" for name in
               ("run", "cooldown", "seed1", "seed2")}
    for name, run in (("run", composition.RUN), ("seed1", composition.SEED1),
                      ("seed2", composition.SEED2)):
        write_losses(folders[name], run, range(1000, 166001, 1000))
    write_losses(folders["cooldown"], composition.COOLDOWN, range(125000, 150001, 1000))
    return folders


def args(folders, out):
    return ["--run-ckpt", str(folders["run"]), "--cooldown-ckpt", str(folders["cooldown"]),
            "--seed1-ckpt", str(folders["seed1"]), "--seed2-ckpt", str(folders["seed2"]),
            "--out", str(out)]


def test_the_composition_sums_the_parts_to_the_total(ckpts, tmp_path):
    composition.main(args(ckpts, tmp_path / "report"))
    with open(tmp_path / "report" / "results" / "loss_parts_binned.tsv") as f:
        lines = list(csv.DictReader(f, delimiter="\t"))
    assert (tmp_path / "report" / "plots" / "loss_composition.png").is_file()
    parts = [float(lines[0][name]) for name in composition.PARTS]
    assert sum(parts) == pytest.approx(float(lines[0]["total"]))
    # 10 x 0.5 l_align + 1.0 sigreg_e + 0.5 sigreg_h + 0.1 x 10 rep: the rest is 12.5.
    assert float(lines[0]["align_dist2to4"]) == pytest.approx(12.5)


def test_the_cooldown_joins_only_at_166k(ckpts, tmp_path):
    assert [title for title, _, _ in composition.panels(parse(ckpts, tmp_path))] == [
        "Timestral data", "Dark green, seed 1", "Dark green, seed 2"]
    write_losses(ckpts["cooldown"], composition.COOLDOWN, range(150000, 166001, 1000), "_r2")
    assert [title for title, _, _ in composition.panels(parse(ckpts, tmp_path))] == [
        "Timestral data", "Timestral data, cooldown", "Dark green, seed 1",
        "Dark green, seed 2"]


def parse(folders, tmp_path):
    import argparse
    return argparse.Namespace(run_ckpt=folders["run"], cooldown_ckpt=folders["cooldown"],
                              seed1_ckpt=folders["seed1"], seed2_ckpt=folders["seed2"],
                              out=tmp_path / "report")
