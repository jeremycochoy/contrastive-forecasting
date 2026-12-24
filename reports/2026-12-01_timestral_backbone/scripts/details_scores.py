"""Fill the `scores` of each run in `details.json` from the CSV files.

The rows come from `results/<run>/scores.csv` when that file exists, and
from `results/scores.csv` for the older runs. Run it again after each new
stop: `python3 scripts/details_scores.py`.
"""
import csv
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def main():
    details_path = EXP / "details.json"
    details = json.loads(details_path.read_text())
    with (EXP / "results/scores.csv").open() as f:
        aggregate = list(csv.DictReader(f))
    for name, obj in details["runs"].items():
        own = EXP / "results" / name / "scores.csv"
        if own.exists():
            with own.open() as f:
                rows = list(csv.DictReader(f))
            source = f"results/{name}/scores.csv"
        else:
            rows = [r for r in aggregate if r["run"] == name]
            source = "results/scores.csv"
        obj["scores"] = {"source": source, "rows": rows}
        print(f"{name}: {len(rows)} rows from {source}")
    details_path.write_text(json.dumps(details, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
