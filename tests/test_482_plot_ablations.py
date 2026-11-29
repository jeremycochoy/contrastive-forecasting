"""#482: the figures of the paper ablations
(reports/2026-11-27_paper_ablations/scripts/plot_ablations.py).

The script reads one score file per run and stop, in the layout of the
follower (``<ff>/results/score_<run>_bb<k>k_h30k_control.txt``), for the
reference and for the 17 rows. The tests write such files in temp folders.
"""
import csv
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "reports" / "2026-11-27_paper_ablations" / "scripts"
REFERENCE = {10: 0.9863, 25: 0.9510, 50: 0.9325, 75: 0.9336, 100: 0.9345,
             125: 0.9412, 150: 0.9260, 166: 0.9303}


def load():
    spec = importlib.util.spec_from_file_location("plot_ablations_482",
                                                  SCRIPTS / "plot_ablations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot = load()
RUNS = plot.load_rows()


def write_score(ff, run, k, value):
    path = ff / "results" / f"score_{run}_bb{k}k_h30k_control.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{value:.4f}\n")


@pytest.fixture
def folders(tmp_path):
    """The reference at each stop, and row r at 0.93 + r / 1000 at each
    stop. Row 4 has scores up to 100k only."""
    ref, abl = tmp_path / "ref", tmp_path / "abl"
    for k, value in REFERENCE.items():
        write_score(ref, RUNS.REF, k, value)
    for row, short, *_ in RUNS.ROWS:
        for k in plot.STOPS:
            if row != 4 or k <= 100:
                write_score(abl, RUNS.run_name(row, short), k, 0.93 + row / 1000)
    return ref, abl


def test_the_table_has_each_row_at_each_stop_with_the_reference(folders):
    lines = plot.table(*folders)
    assert len(lines) == 17 * len(plot.STOPS)
    for line in lines:
        assert line["reference"] == REFERENCE[line["stop_k"]]
        want = (None if line["row"] == 4 and line["stop_k"] > 100
                else 0.93 + line["row"] / 1000)
        assert line["gm_mase"] == (pytest.approx(want) if want else None)


def test_a_missing_score_file_reads_as_none(tmp_path):
    assert plot.score(tmp_path, "nothing", 166) is None


def test_the_unrounded_score_of_the_result_rows_comes_before_the_score_file(tmp_path):
    gm = plot.gm_crps_module()
    naive = list(gm.read(gm.SEASONAL_NAIVE).items())[:4]
    write_score(tmp_path, "run", 100, 0.5)
    path = tmp_path / "heads" / "eval" / "run_bb100k_h30k_control" / "gift" / "all_results.csv"
    path.parent.mkdir(parents=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", gm.MASE])
        writer.writerows([name, float(row[gm.MASE]) * 0.912345678] for name, row in naive)
    assert plot.score(tmp_path, "run", 100) == pytest.approx(0.912345678)
    assert plot.score(tmp_path, "run", 150) is None  # no result rows and no score file


def test_main_writes_the_table_and_the_two_figures(folders, tmp_path):
    out = tmp_path / "report"
    plot.main(["--ref-ff", str(folders[0]), "--ablation-ff", str(folders[1]),
               "--out", str(out)])
    with open(out / "results" / "ablation_gm_mase.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 136
    final = [r for r in rows if r["stop_k"] == "166"]
    assert [r["reference"] for r in final] == ["0.9303"] * 17
    assert final[3]["gm_mase"] == ""  # row 4 has no 166k score
    for name in ("ablation_gm_mase_166k.png", "ablation_gm_mase_steps.png"):
        assert (out / "plots" / name).stat().st_size > 10_000


def test_the_second_training_of_the_reference_has_its_column_and_curve(folders, tmp_path):
    write_score(folders[1], plot.REF2, 10, 0.9871)
    write_score(folders[1], plot.REF2, 166, 0.9290)
    lines = plot.table(*folders)
    want = {10: 0.9871, 166: 0.9290}
    assert all(line["reference_seed2"] == want.get(line["stop_k"]) for line in lines)
    out = tmp_path / "report"
    plot.main(["--ref-ff", str(folders[0]), "--ablation-ff", str(folders[1]),
               "--out", str(out)])
    with open(out / "results" / "ablation_gm_mase.csv") as f:
        final = [r for r in csv.DictReader(f) if r["stop_k"] == "166"]
    assert [r["reference_seed2"] for r in final] == ["0.929"] * 17
    for name in ("ablation_gm_mase_166k.png", "ablation_gm_mase_steps.png"):
        assert (out / "plots" / name).stat().st_size > 10_000


def test_the_crps_figures_read_the_crps_table(tmp_path):
    path = tmp_path / "gm_crps.csv"
    row1 = RUNS.run_name(1, RUNS.ROWS[0][1])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "run", "stop_k", "gm_crps", "gm_mase", "configs"])
        for k in plot.STOPS:
            writer.writerow(["Reference, seed 1", RUNS.REF, k, 0.66, 0.93, 97])
            writer.writerow(["No synthetic series", row1, k, 0.67, 0.94, 97])
        writer.writerow(["Reference, seed 2", plot.REF2, 10, 0.69, 0.97, 97])
    out = tmp_path / "report"
    plot.main(["--metric", "crps", "--crps-table", str(path), "--out", str(out)])
    with open(out / "results" / "ablation_gm_crps.csv") as f:
        rows = list(csv.DictReader(f))
    first = [r for r in rows if r["run"] == row1]
    assert [r["gm_crps"] for r in first] == ["0.67"] * len(plot.STOPS)
    assert {r["reference"] for r in rows} == {"0.66"}
    assert [r["reference_seed2"] for r in first][:2] == ["0.69", ""]
    for name in ("ablation_gm_crps_166k.png", "ablation_gm_crps_steps.png"):
        assert (out / "plots" / name).stat().st_size > 10_000
