"""#482: GM-Relative CRPS and MASE from per-configuration GIFT-Eval results
(reports/2026-11-27_paper_ablations/scripts/gm_crps.py). The tests write small CSVs."""
import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"
spec = importlib.util.spec_from_file_location("gm_crps_482", SCRIPTS / "gm_crps.py")
gm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gm)


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", gm.MASE, gm.CRPS])
        writer.writeheader()
        writer.writerows(rows)
    return gm.read(path)


def test_the_geometric_mean_of_the_ratios_to_the_seasonal_naive(tmp_path):
    naive = write(tmp_path / "sn.csv", [{"dataset": "a", gm.MASE: 2.0, gm.CRPS: 1.0},
                                        {"dataset": "b", gm.MASE: 1.0, gm.CRPS: 4.0}])
    run = write(tmp_path / "run.csv", [{"dataset": "a", gm.MASE: 1.0, gm.CRPS: 2.0},
                                       {"dataset": "b", gm.MASE: 2.0, gm.CRPS: 2.0}])
    assert gm.gm_relative(run, naive, gm.MASE) == (pytest.approx(1.0), 2)  # 0.5 and 2
    assert gm.gm_relative(run, naive, gm.CRPS) == (pytest.approx(1.0), 2)  # 2 and 0.5


def test_a_configuration_with_no_seasonal_naive_value_is_left_out(tmp_path):
    naive = write(tmp_path / "sn.csv", [{"dataset": "a", gm.MASE: 2.0, gm.CRPS: 1.0}])
    run = write(tmp_path / "run.csv", [{"dataset": "a", gm.MASE: 1.0, gm.CRPS: 0.5},
                                       {"dataset": "z", gm.MASE: 9.0, gm.CRPS: 9.0}])
    assert gm.gm_relative(run, naive, gm.CRPS) == (pytest.approx(0.5), 1)
