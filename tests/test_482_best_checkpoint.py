"""#482: the comparison at the best checkpoint with its certainty
(reports/2026-11-27_paper_ablations/scripts/best_checkpoint.py and plot_comparison.py)."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_482", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


best, plot = load("best_checkpoint"), load("plot_comparison")
ONE = np.array([1.0, 1.0])  # two datasets with one configuration each


def write_results(path, values, factor=1):
    """The results of one run and stop: the MASE values, and the CRPS values ``factor`` times larger."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", best.GM.MASE, best.GM.CRPS])
        writer.writerows([name, value, value * factor] for name, value in values.items())


def test_the_configurations_of_one_dataset_and_the_m4_sets_stay_together():
    assert [best.dataset(c) for c in ("m4_weekly/W/short", "m4_daily/D/short", "ett1/15T/long", "ett1/H/short")] \
        == ["m4", "m4", "ett1", "ett1"]


def test_the_best_checkpoint_has_the_lowest_gm_mase_for_both_metrics():
    sums = {"gm_mase": np.log([[[0.9, 0.9], [0.8, 0.8]]] * 3), "gm_crps": np.log([[[0.5, 0.5], [0.7, 0.7]]] * 3)}
    seen, stops = best.compare(sums, ONE, np.ones((1, 2)))
    assert stops[:, 0].tolist() == [1, 1, 1]
    assert seen["gm_mase"]["best"][0, 0] == pytest.approx(0.8)
    assert seen["gm_crps"]["best"][0, 0] == pytest.approx(0.7)  # the stop of the GM-MASE, not the lowest CRPS
    assert seen["gm_crps"]["166k"][0, 0] == pytest.approx(0.7)


def test_a_draw_weights_the_datasets_and_selects_the_best_checkpoint_again():
    sums = {"gm_mase": np.log([[[0.8, 1.0], [1.0, 0.8]]]), "gm_crps": np.log([[[0.8, 1.0], [1.0, 0.8]]])}
    drawn, stops = best.compare(sums, ONE, np.array([[2.0, 0.0], [0.0, 2.0]]))
    assert stops[0].tolist() == [0, 1]
    assert drawn["gm_mase"]["best"][0] == pytest.approx([0.8, 0.8])


def test_the_gap_is_against_both_references_and_the_certainty_of_seed_2_against_seed_1():
    arrays = np.log([[[1.0, 1.0]], [[1.1, 1.1]], [[1.2, 1.2]]])
    runs = [("", "Reference, seed 1", "", ""), ("", "Reference, seed 2", "", ""), (1, "row", "", "")]
    lines = best.table(runs, {"gm_mase": arrays, "gm_crps": -arrays}, ONE, 100)
    seed2 = {r["metric"]: r["certainty_166k"] for r in lines if r["name"] == "Reference, seed 2"}
    assert seed2 == {"gm_mase": "1.00000", "gm_crps": "0.00000"}
    (row,) = [r for r in lines if r["name"] == "row" and r["metric"] == "gm_mase"]
    assert (row["gap_166k"], row["gap_best"]) == ("+0.150000", "+0.150000")


def test_each_configuration_counts_once_in_the_geometric_mean(tmp_path, monkeypatch):
    """Dataset a has two configurations and the M4 sets count as one dataset of three."""
    naive = {name: {best.GM.MASE: v, best.GM.CRPS: 2 * v} for name, v in
             (("a/H/short", 2.0), ("a/D/short", 4.0), ("m4_daily/D/short", 1.0), ("m4_weekly/W/short", 8.0),
              ("m4_yearly/A/short", 5.0))}
    ratios = dict(zip(naive, (0.5, 0.9, 1.2, 0.7, 1.1)))
    for k in best.ABL.STOPS:
        write_results(tmp_path / "heads" / "eval" / f"run_bb{k}k_h30k_control" / "gift" / "all_results.csv",
                      {n: r * naive[n][best.GM.MASE] for n, r in ratios.items()}, factor=2)
    sums, counts = best.load_sums([("", "run", tmp_path, "run")] * 3, naive)
    assert counts.tolist() == [2.0, 3.0]
    seen, _ = best.compare(sums, counts, np.ones((1, 2)))
    for metric in ("gm_mase", "gm_crps"):
        assert seen[metric]["166k"][0, 0] == pytest.approx(np.prod(list(ratios.values())) ** (1 / 5))
    drawn, _ = best.compare(sums, counts, np.array([[2.0, 0.0]]))
    assert drawn["gm_mase"]["166k"][0, 0] == pytest.approx((0.5 * 0.9) ** 0.5)


def test_the_certainty_is_the_share_of_draws_with_a_positive_gap():
    worse_on = {"both": [1.2, 1.2], "none": [0.9, 0.9], "the first": [1.2, 0.9]}
    arrays = np.log([[[1.0, 1.0]]] * 2 + [[values] for values in worse_on.values()])
    runs = [("", "Reference, seed 1", "", ""), ("", "Reference, seed 2", "", "")] + [(i, n, "", "") for i, n in
                                                                                     enumerate(worse_on, 1)]
    lines = {r["name"]: r for r in best.table(runs, {"gm_mase": arrays, "gm_crps": arrays}, ONE, 20_000)
             if r["metric"] == "gm_mase"}
    assert lines["both"]["certainty_166k"] == "1.00000" and lines["none"]["certainty_best"] == "0.00000"
    # Both datasets once: sqrt(1.2 * 0.9) is above 1, thus only two draws of the second dataset are better.
    assert float(lines["the first"]["certainty_166k"]) == pytest.approx(0.75, abs=0.02)
    assert lines["both"]["gap_166k"] == "+0.200000" and "gap_166k" not in lines["Reference, seed 2"]
    assert lines["Reference, seed 2"]["certainty_166k"] == "0.00000"  # equal to seed 1 in each draw
    assert "certainty_166k" not in lines["Reference, seed 1"]


@pytest.mark.parametrize("text, want", [("0.99999", ">99.9 %"), ("0.00010", "<0.1 %"), ("0.99867", "99.9 %"),
                                        ("0.98782", "98.8 %"), ("0.51", "51 %"), ("0.0421", "4.2 %")])
def test_a_certainty_as_a_percentage(text, want):
    assert best.percent(text) == want


@pytest.fixture
def report(tmp_path, monkeypatch):
    """A report folder with best_checkpoint.csv of small result files: row r scores 1 + r / 100
    at each stop, and the two references score 1. Plus a verdict table with a noise of 0.05."""
    naive = {"a/H/short": {best.GM.MASE: 1.0, best.GM.CRPS: 1.0}, "b/H/short": {best.GM.MASE: 1.0, best.GM.CRPS: 1.0}}
    monkeypatch.setattr(best.GM, "naive_rows", lambda: naive)
    for folder in ("HP64", "CF482"):
        monkeypatch.setattr(best.GM, folder, tmp_path / folder)
    for row, _, ff, run in best.run_list():
        for k in best.ABL.STOPS:
            path = ff / "heads" / "eval" / f"{run}_bb{k}k_h30k_control" / "gift" / "all_results.csv"
            write_results(path, dict.fromkeys(naive, 1 + (row or 0) / 100))
    (tmp_path / "out" / "results").mkdir(parents=True)
    best.main(["--out", str(tmp_path / "out"), "--draws", "200"])
    with open(tmp_path / "out" / "results" / "verdict_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([["metric", "noise"], ["gm_mase", "0.0500"], ["gm_crps", "0.0500"]])
    return tmp_path / "out"


def test_main_writes_one_line_per_metric_and_run(report):
    with open(report / "results" / "best_checkpoint.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 19
    last = rows[18]
    assert (last["name"], last["best_stop_k"], last["at_166k"]) == ("No SIGReg", "10", "1.170000")
    assert (last["gap_best"], last["certainty_best"]) == ("+0.170000", "1.00000")
    assert rows[0]["gap_166k"] == "" and rows[0]["name"] == "Reference, seed 1"


def test_a_result_file_with_a_missing_configuration_stops_the_script(report, tmp_path):
    _, _, ff, run = best.run_list()[2]
    write_results(ff / "heads" / "eval" / f"{run}_bb10k_h30k_control" / "gift" / "all_results.csv", {"a/H/short": 1.0})
    with pytest.raises(SystemExit, match="has 1 configurations"):
        best.main(["--out", str(report), "--draws", "10"])


def test_the_comparison_figures_give_bold_certainties_outside_the_band(report):
    plot.main(["--out", str(report)])
    for metric in ("gm_mase", "gm_crps"):
        assert (report / "plots" / f"ablation_{metric}_166k_best.png").stat().st_size > 10_000
    references, rows, noise = plot.read(report, "gm_mase")
    ys = plot.positions(rows)
    fig, ax = plot.plt.subplots()
    plot.panel(ax, "best", references, rows, ys, noise)
    weights = {round(t.get_position()[1], 3): t.get_fontweight() for t in ax.texts if t.get_text().endswith("%")}
    assert weights[ys[4]] == "normal" and weights[ys[6]] == "bold"  # gaps 0.04 and 0.06, noise 0.05
    plot.plt.close(fig)


def test_the_rows_of_two_parts_have_a_gap():
    ys = plot.positions([1, 2, 3, 4])  # the data rows and the first input row
    assert (ys[1], ys[2], ys[3], ys[4]) == (0.0, 1.0, 2.0, 4.0)
