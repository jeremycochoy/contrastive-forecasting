"""A check of step4_fp32.py on real files (#486): the 8 fp16 heads of ab04 under the fp32 name.

The script copies into a temporary folder the score file, the eval table and
the train logs of each fp16 head of ab04 (from its source folder, step4b or
step4box, as in collect_step4.py), with the fp32 name. Then it runs
step4_fp32.py 3 times, on a copy of the report files:
  1. The copy: each difference is 0, each head has 83 skips, and the verdict
     and the margin of each metric are those of results/step4_verdicts.csv.
     The head-seed noise is that of the selected head in search_scores.csv.
  2. The CRPS of each config x 1.003 and no skip line: GM-CRPS goes up at
     each stop, above the head-seed noise. GM-MASE does not change, and the
     heads have 0 skips.
  3. A second copy with no 75k score, with --allow-missing: 14 lines, the
     fp32 verdict "partial" with no margin, and 75k in fp32_missing_stops.
The script writes nothing into the report folder or the step-4 folders.

Usage: python3 check_step4_fp32.py [--out <report folder>] <step4b> <step4box>
"""
import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step4_fp32  # noqa: E402
from collect_step4 import scored_stops  # noqa: E402
from src.gift_scores import CRPS_COLUMN  # noqa: E402

RUN = step4_fp32.RUN
OLD, NEW = f"_{step4_fp32.SELECTED}_s", f"_{step4_fp32.VARIATION}_s"
REPORT_FILES = ["step4_scores.csv", "step4_skip_steps.csv", "step4_verdicts.csv",
                "search_scores.csv"]


def copy_heads(folders, target):
    """The fp16 heads of RUN under the fp32 name, in ``target``."""
    for run, k, score, gift in scored_stops(folders):
        if run != RUN:
            continue
        tag = score.name[len("score_"):-len(".txt")].replace(OLD, NEW)
        (target / RUN / "results").mkdir(parents=True, exist_ok=True)
        shutil.copy(score, target / RUN / "results" / f"score_{tag}.txt")
        (target / RUN / "heads" / tag / "gift").mkdir(parents=True)
        shutil.copy(gift / "all_results.csv", target / RUN / "heads" / tag / "gift")
    (target / RUN / "logs").mkdir()
    for folder in folders:
        for log in sorted((folder / RUN / "logs").glob("train_*.log")):
            text = log.read_text(errors="replace").replace(OLD, NEW)
            name = f"train_{folder.name}_{log.name[len('train_'):]}"
            (target / RUN / "logs" / name).write_text(text)


def change_copy(target):
    """The CRPS of each config x 1.003, and no skip line."""
    for table in target.glob(f"{RUN}/heads/*/gift/all_results.csv"):
        with open(table) as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row[CRPS_COLUMN] = repr(float(row[CRPS_COLUMN]) * 1.003)
        with open(table, "w", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for log in target.glob(f"{RUN}/logs/train_*.log"):
        log.write_text("".join(line for line in log.read_text().splitlines(True)
                               if "NaN/Inf loss detected" not in line))


def run_check(report, fp32, *flags):
    step4_fp32.main(["--out", str(report), *flags, str(fp32)])
    with open(report / "results" / "step4_fp32.csv") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    p.add_argument("folders", nargs=2, type=Path, help="step4b and step4box")
    a = p.parse_args(argv)
    with open(a.out / "results" / "step4_verdicts.csv") as f:
        old = {r["metric"]: r for r in csv.DictReader(f)
               if r["row"] == str(step4_fp32.step4_verdicts.row_of(RUN))}
    with tempfile.TemporaryDirectory() as tmp:
        report, fp32 = Path(tmp) / "report", Path(tmp) / "step4_fp32"
        (report / "results").mkdir(parents=True)
        for name in REPORT_FILES:
            shutil.copy(a.out / "results" / name, report / "results" / name)
        copy_heads(a.folders, fp32)
        rows = run_check(report, fp32)
        assert len(rows) == 16, len(rows)
        noise, source = step4_fp32.head_seed_noise(report / "results" / "search_scores.csv")
        for r in rows:
            assert float(r["fp32_minus_fp16"]) == 0 and r["above_noise"] == "no", r
            assert r["skipped_fp16"] == r["skipped_fp32"] == "83", r
            assert (r["verdict_fp32"], r["margin_fp32"]) == (
                old[r["metric"]]["verdict"], old[r["metric"]]["margin"]), r
            assert (r["head_seed_noise"], r["head_seed_noise_source"]) == (
                f"{noise[r['metric']]:.6f}", source), r
            assert r["fp32_missing_stops"] == "", r
        print("check 1: 16 lines, differences 0, 83 skips for each head, "
              "the verdicts and margins of step4_verdicts.csv, the head-seed "
              f"noise {noise['gm_mase']:.6f} GM-MASE and {noise['gm_crps']:.6f} "
              f"GM-CRPS from {source}")
        change_copy(fp32)
        rows = run_check(report, fp32)
        for r in rows:
            if r["metric"] == "gm_crps":
                assert float(r["fp32_minus_fp16"]) > 0 and r["above_noise"] == "yes", r
            else:
                assert float(r["fp32_minus_fp16"]) == 0, r
            assert r["skipped_fp32"] == "0", r
        print("check 2: GM-CRPS above the head-seed noise at 8 of 8 stops, "
              "GM-MASE the same, 0 skips")
        no75 = Path(tmp) / "step4_fp32_no75k"
        copy_heads(a.folders, no75)
        next((no75 / RUN / "results").glob("score_*_bb75k_*.txt")).unlink()
        rows = run_check(report, no75, "--allow-missing")
        assert len(rows) == 14 and "75" not in {r["stop_k"] for r in rows}, rows
        for r in rows:
            assert (r["verdict_fp32"], r["margin_fp32"], r["fp32_missing_stops"]) == (
                "partial", "", "75k"), r
            assert (r["verdict_fp16"], r["margin_fp16"]) == (
                old[r["metric"]]["verdict"], old[r["metric"]]["margin"]), r
        print("check 3: no 75k score: 14 lines, the fp32 verdict partial with "
              "no margin, 75k in fp32_missing_stops")


if __name__ == "__main__":
    main()
