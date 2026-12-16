"""The Relative values (MASE over the MASE of the seasonal naive) of some GIFT-Eval configs at some stops of runs of
cf#513, from the full-context B4 summary of each stop (eval/<k>k/b4_<sha8>/gift_eval_results/summary.txt).

    python3 rel_configs.py --stops 25 50 75 --runs <run> [<control run>] --configs <config> [<config> ...]
        [--cf /home/jupyter/cf_runs/cf-513]
"""
import argparse
import re
from pathlib import Path


def relative(cf, run, k):
    """{config: Relative} of the full-context B4 score of run at stop k, or None."""
    folder = Path(cf) / run / "eval" / f"{k}k"
    for d in sorted(folder.glob("b4_*")):
        if not re.fullmatch(r"b4_[0-9a-f]{8}", d.name):
            continue
        path = d / "gift_eval_results" / "summary.txt"
        if path.is_file():
            out = {}
            for line in path.read_text().splitlines():
                m = re.fullmatch(r"(\S+/\S+/\S+)\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)", line.strip())
                if m:
                    out[m.group(1)] = float(m.group(2))
            return out
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stops", nargs="+", type=int, required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--cf", default="/home/jupyter/cf_runs/cf-513")
    a = p.parse_args()
    for run in a.runs:
        values = {k: relative(a.cf, run, k) for k in a.stops}
        print(f"`{run}`, Relative (MASE / seasonal naive MASE) at the full context:")
        print("")
        print("| Config | " + " | ".join(f"{k}k" for k in a.stops) + " |")
        print("|---|" + "---|" * len(a.stops))
        for c in a.configs:
            cells = [f"{values[k][c]:.4f}" if values[k] and c in values[k] else "-" for k in a.stops]
            print(f"| {c} | " + " | ".join(cells) + " |")
        print("")


if __name__ == "__main__":
    main()
