"""The summary of score.py: GM-MASE and GM-CRPS over all the configurations, then over each term."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import score  # noqa: E402

# The MASE and the CRPS of each term, as multiples of the values of the seasonal naive.
RATIOS = {"short": (1.0, 0.5), "medium": (2.0, 1.0), "long": (4.0, 2.0)}


def test_the_summary_gives_each_term(tmp_path):
    with open(score.NAIVE) as f:
        naive = list(csv.DictReader(f))
    path = tmp_path / "all_results.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "model"] + [f"eval_metrics/{c}" for c in score.COLUMNS] + ["domain", "num_variates"])
        for row in naive:
            values = {c: float(row[f"eval_metrics/{c}"]) for c in score.COLUMNS}
            mase, crps = RATIOS[row["dataset"].rsplit("/", 1)[1]]
            values["MASE[0.5]"] *= mase
            values["mean_weighted_sum_quantile_loss"] *= crps
            writer.writerow([row["dataset"], score.MODEL_NAME] + list(values.values()) + [row["domain"], row["num_variates"]])
    score.summary(score.read_scores(path), tmp_path / "summary.txt")
    lines = (tmp_path / "summary.txt").read_text().splitlines()
    mase = np.exp((21 * np.log(2.0) + 21 * np.log(4.0)) / 97)   # 55 short, 21 medium and 21 long configurations
    assert lines[-5:] == [f"GM-MASE (97 configs): {mase:.4f}", f"GM-CRPS (97 configs): {mase / 2:.4f}",
                          "short (55 configs): GM-MASE 1.0000, GM-CRPS 0.5000",
                          "medium (21 configs): GM-MASE 2.0000, GM-CRPS 1.0000",
                          "long (21 configs): GM-MASE 4.0000, GM-CRPS 2.0000"]
