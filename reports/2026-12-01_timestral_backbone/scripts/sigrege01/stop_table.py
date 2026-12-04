"""The table of one stop of timestral_w4096_tau03_sigrege01 (cf#513) against timestral_w4096_tau03 (the reference).

It reads the score files of the elisa pull folders ($CF/<run>/results_box/score_<save>_<label>_<sha8>.txt) of
both runs, for the 2 B4 scores of the stop (label b4: the full context of 4,096 values; label b4_c1024:
--context 1024). It prints a Markdown table: GM-MASE and GM-CRPS of each run, the difference (new run minus
the reference) and its verdict against the noise thresholds of the report (0.0186 GM-MASE, 0.0105 GM-CRPS).
Lower is better. A stop with no reference score prints "-" for the reference.
    python3 stop_table.py <k>
"""
import os
import re
import sys
from pathlib import Path

CF = Path(os.environ.get("CF", "/home/jupyter/cf_runs/cf-513"))
NEW, REF = "timestral_w4096_tau03_sigrege01", "timestral_w4096_tau03"
NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}
LABELS = (("b4", "full (4,096)"), ("b4_c1024", "1,024"))


def score(run, k, label):
    """{metric: value} of the score file of run at stop k with this label, or None."""
    pat = re.compile(rf"score_{run}(_r\d+)?_{k}k_{label}_[0-9a-f]{{8}}\.txt")
    files = sorted(p for p in (CF / run / "results_box").glob("score_*.txt") if pat.fullmatch(p.name))
    if not files:
        return None
    text = files[-1].read_text()
    return {m: float(re.search(rf"^{m} \(97 configs\): ([0-9.]+)", text, re.M).group(1)) for m in NOISE}


def verdict(diff, metric):
    if diff is None:
        return "-"
    if diff < -NOISE[metric]:
        return "better"
    if diff > NOISE[metric]:
        return "worse"
    return "within noise"


def main(k):
    rows = ["| Context | GM-MASE new | GM-MASE ref | Diff | GM-CRPS new | GM-CRPS ref | Diff |",
            "|---|---|---|---|---|---|---|"]
    for label, name in LABELS:
        new, ref = score(NEW, k, label), score(REF, k, label)
        if new is None:
            rows.append(f"| {name} | no score yet |  |  |  |  |  |")
            continue
        cells = [name]
        for m in NOISE:
            d = None if ref is None else new[m] - ref[m]
            cells += [f"{new[m]:.4f}", "-" if ref is None else f"{ref[m]:.4f}",
                      "-" if d is None else f"{d:+.4f} ({verdict(d, m)})"]
        rows.append("| " + " | ".join(cells) + " |")
    print("\n".join(rows))


if __name__ == "__main__":
    main(int(sys.argv[1]))
