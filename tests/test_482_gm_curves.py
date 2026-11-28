"""#482: the GM-MASE and GM-CRPS curves against the steps (scripts/plot_gm_curves.py)."""
import csv
import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"
spec = importlib.util.spec_from_file_location("plot_gm_curves_482", SCRIPTS / "plot_gm_curves.py")
curves = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curves)


def test_main_draws_the_three_series(tmp_path):
    table, out = tmp_path / "gm_crps.csv", tmp_path / "curves.png"
    with open(table, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "run", "stop_k", "gm_crps", "gm_mase", "configs"])
        for series, _, _ in curves.SERIES:
            for k in (10, 50, 166):
                writer.writerow([series, "r", k, 0.68, 0.95, 97])
    curves.main(["--table", str(table), "--out", str(out)])
    assert out.stat().st_size > 10_000
