"""#482: the step coverage of the loss files (reports/2026-11-27_paper_ablations/scripts/check_loss_gaps.py).
The tests write small loss CSVs in temp folders."""
import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"
spec = importlib.util.spec_from_file_location("check_loss_gaps_482", SCRIPTS / "check_loss_gaps.py")
gaps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gaps)

RUN = "g166b_w320e6f6_ab00_test"


@pytest.fixture
def runs_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(gaps, "CF", tmp_path)
    return tmp_path


def write_leg(folder, name, steps):
    ckpt = folder / RUN / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    with open(ckpt / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        writer.writerows([step, 1.0] for step in steps)


def test_a_later_leg_replaces_the_rows_from_its_first_step(runs_folder):
    write_leg(runs_folder, f"{RUN}_losses.csv", range(1, 131))
    write_leg(runs_folder, f"{RUN}_r2_losses.csv", range(101, 201))
    covered, found = gaps.coverage(RUN)
    assert covered == list(range(1, 201)) and found == []
    assert [(first, last) for first, last, *_ in gaps.legs(RUN)] == [(1, 130), (101, 200)]


def test_a_missing_leg_is_a_gap(runs_folder):
    write_leg(runs_folder, f"{RUN}_losses.csv", range(1, 101))
    write_leg(runs_folder, f"{RUN}_r2_losses.csv", range(151, 201))
    covered, found = gaps.coverage(RUN)
    assert found == [(100, 151)] and covered[-1] == 200


def test_main_lists_the_gaps_of_more_than_2_steps_and_no_other(runs_folder, tmp_path, capsys):
    write_leg(runs_folder, f"{RUN}_losses.csv", [1, 2, 4, 5, 9])
    gaps.main(["--out", str(tmp_path / "out" / "coverage.txt")])
    text = (tmp_path / "out" / "coverage.txt").read_text()
    assert "gaps > 2 steps: [(5, 9)]" in text and "steps 1..9" in text


def test_the_loss_files_of_another_run_do_not_count(runs_folder):
    write_leg(runs_folder, f"{RUN}_losses.csv", range(1, 11))
    write_leg(runs_folder, f"{RUN}_extra_losses.csv", range(50, 61))
    covered, _ = gaps.coverage(RUN)
    assert covered == list(range(1, 11))
