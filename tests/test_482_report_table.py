"""#482: the table generator of the report (scripts/report_table.py)."""
import csv
import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "reports" / "2026-11-27_paper_ablations" / "scripts"
spec = importlib.util.spec_from_file_location("report_table_482", SCRIPTS / "report_table.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write_table(path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "name", "at_166k", "gap_166k", "gap_mean",
                                               "stops_above", "noise", "verdict"])
        writer.writeheader()
        for name, value, final in (("Instance normalization", "1.0423", True), ("No SIGReg", "", False)):
            for metric in ("gm_mase", "gm_crps"):
                writer.writerow({"metric": metric, "name": name, "at_166k": value if final else "",
                                 "gap_166k": "+0.1120" if final else "", "gap_mean": "+0.1",
                                 "stops_above": "8 of 8", "noise": "0.0065", "verdict": "worse" if final else "partial"})


def write_best(path):
    """The reference lines (no gap, the certainty of seed 2 against seed 1) and one row."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "name", "best_stop_k", "at_best", "gap_best",
                                               "certainty_best", "certainty_166k"])
        writer.writeheader()
        for metric in ("gm_mase", "gm_crps"):
            for name, gap, c in (("Reference, seed 1", "", ""), ("Reference, seed 2", "", "0.72"),
                                 ("No mixup", "+0.006108", "0.99999")):
                writer.writerow({"metric": metric, "name": name, "best_stop_k": "150", "at_best": "0.934052",
                                 "gap_best": gap, "certainty_best": c, "certainty_166k": c})


def test_the_two_tables_are_replaced_and_the_text_around_them_stays(tmp_path):
    table, best, md = tmp_path / "verdict_table.csv", tmp_path / "best_checkpoint.csv", tmp_path / "report.md"
    write_table(table)
    write_best(best)
    md.write_text("# Title\n\n| Change | GM-MASE at 166k steps |\n|---|---|\n| old | 1 |\n\nmiddle\n\n"
                  "| Run | Best checkpoint (steps) |\n|---|---|\n| older | 2 |\n\nend\n")
    report.main(["--report", str(md), "--table", str(table), "--best", str(best)])
    text = md.read_text()
    assert text.startswith("# Title") and text.endswith("end\n") and "\nmiddle\n" in text
    assert "Instance normalization (the losses use only the anchors whose next patch follows the context, " in text
    assert "score minus the mean of the two references" in text
    assert "| No SIGReg | not scored yet |" in text and "| old" not in text
    assert "noise of one training: 0.0065" in text
    assert "| No mixup | 150k | 0.9341 | +0.0061 | >99.9 % | >99.9 % | 0.9341 |" in text
    assert "| Reference, seed 1 | 150k | 0.9341 |  |  |  | 0.9341 |  |  |  |" in text
    assert "| Reference, seed 2 (certainty that seed 2 is worse than seed 1) | 150k | 0.9341 |  | 72 % | 72 % |" in text
