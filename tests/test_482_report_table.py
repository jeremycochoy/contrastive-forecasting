"""#482: the verdict table generator of the report (scripts/report_table.py)."""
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


def test_the_table_is_replaced_and_the_text_around_it_stays(tmp_path):
    table, md = tmp_path / "verdict_table.csv", tmp_path / "report.md"
    write_table(table)
    md.write_text("# Title\n\n| Change | x |\n|---|---|\n| old | 1 |\n\nend\n")
    report.main(["--report", str(md), "--table", str(table)])
    text = md.read_text()
    assert text.startswith("# Title") and text.endswith("end\n")
    assert "Instance normalization (the losses keep only the anchors whose next patch comes after the context, " in text
    assert "the head trains on the uni2ts split between context and target)" in text
    assert "row minus the mean of the two references" in text
    assert "| No SIGReg | not scored yet |" in text and "| old |" not in text
    assert "noise of one training: 0.0065" in text
