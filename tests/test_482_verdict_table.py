"""#482: the verdict table (reports/2026-11-27_paper_ablations/scripts/verdict_table.py)."""
import csv
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"
spec = importlib.util.spec_from_file_location("verdict_table_482", SCRIPTS / "verdict_table.py")
verdicts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verdicts)


def line(row, stop, value, ref, ref2):
    return dict(row=row, stop_k=stop, value=value, ref=ref, ref2=ref2)


def test_the_gap_is_against_the_mean_of_the_two_references_where_both_exist():
    assert verdicts.gap(line(1, 50, 0.95, 0.93, 0.95)) == pytest.approx(0.01)
    assert verdicts.gap(line(1, 100, 0.95, 0.93, None)) == pytest.approx(0.02)


def test_the_noise_is_the_largest_gap_of_the_two_references_from_50k_on():
    lines = [line(1, 10, 0.9, 0.98, 0.97), line(1, 50, 0.95, 0.93, 0.936), line(1, 75, 0.95, 0.933, 0.938)]
    assert verdicts.noise(lines) == (pytest.approx(0.006), [50, 75])


@pytest.mark.parametrize("gaps, want", [([0.02, 0.03], "worse"), ([-0.03, -0.02], "better"),
                                        ([0.02, 0.003], "no clear difference"), ([], "not scored yet")])
def test_the_verdict_rule(gaps, want):
    assert verdicts.verdict(gaps, 0.01, True) == want


def test_a_row_with_no_166k_score_is_partial():
    assert verdicts.verdict([0.02, 0.03], 0.01, False) == "partial"


def test_the_verdict_over_all_stops_uses_the_gaps_and_the_noise_of_all_stops():
    lines = [line(1, 10, 0.95, 0.94, 0.90), line(1, 50, 0.96, 0.93, 0.936), line(1, 166, 0.96, 0.93, None)]
    (row,) = verdicts.rows_of(lines, *verdicts.noise(lines), {1: "row 1"})
    assert row["verdict"] == "worse"  # from 50k on: gaps 0.027 and 0.03 against 0.006
    assert row["verdict_all_stops"] == "no clear difference"  # the 10k gap is 0.03 against the noise 0.04


def test_main_writes_the_table_of_both_metrics(tmp_path):
    for key, name in verdicts.METRICS:
        path = tmp_path / "results" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["row", "stop_k", key, "reference", "reference_seed2"])
            writer.writeheader()
            for row in (1, 2):
                for k in (10, 50, 75, 100, 125, 150, 166):
                    writer.writerow({"row": row, "stop_k": k, key: 0.94 + row / 100, "reference": 0.93,
                                     "reference_seed2": 0.935 if k <= 75 else ""})
    verdicts.main(["--out", str(tmp_path)])
    with open(tmp_path / "results" / "verdict_table.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and {r["metric"] for r in rows} == {"gm_mase", "gm_crps"}
    assert {r["noise"] for r in rows} == {"0.0050"}
    assert all(r["verdict"] == "worse" for r in rows)
