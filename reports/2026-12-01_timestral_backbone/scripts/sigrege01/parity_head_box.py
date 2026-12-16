"""The parity check of a head box of cf#513 (PR comment 7673052097): the head of one save, trained from step 0 on the head
box, against the head of the same save on the trainer box, with the same code, seed and batches.

It compares the losses at each step and the 2 B4 scores (the full context and --context 1024). Each difference of the
scores must be well below the noise thresholds (0.0186 GM-MASE, 0.0105 GM-CRPS). The check passes when each one is at
most half of its threshold. Between half and the whole threshold it says ASK, above it FAIL.

    python3 parity_head_box.py <folder of the first head> <folder of the second head> <run> <k> [<sha8 of the score code>]
Each folder has the layout of the elisa pull folder: heads/checkpoints/ and eval/<k>k/. Exit code 0 at a pass, else 1.
"""
import csv
import re
import statistics
import sys
from pathlib import Path

NOISE = {"GM-MASE": 0.0186, "GM-CRPS": 0.0105}


def losses(folder, run, k):
    found = sorted((folder / "heads" / "checkpoints").glob(f"{run}*_{k}k_resblock*_losses.csv"))
    if len(found) != 1:
        raise SystemExit(f"{len(found)} loss files of the {k}k head in {folder}")
    with open(found[0]) as f:
        return {int(r["step"]): (float(r["loss"]), r["hf_rows_consumed"]) for r in csv.DictReader(f)}


def score(folder, k, label, sha):
    """({metric: GM}, {configuration: Relative}) of one summary.txt."""
    text = (folder / "eval" / f"{k}k" / f"{label}_{sha}" / "gift_eval_results" / "summary.txt").read_text()
    gm = {x: float(re.search(rf"^{x} \(97 configs\): ([0-9.]+)", text, re.M).group(1)) for x in NOISE}
    rows = re.findall(r"^(\S+/\S+)\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)\s*$", text, re.M)
    return gm, {name: float(v) for name, v in rows}


def main():
    first, second, run, k = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    sha = sys.argv[5] if len(sys.argv) > 5 else "5642826f"
    a, b = losses(first, run, k), losses(second, run, k)
    steps = sorted(set(a) & set(b))
    diff = [abs(a[s][0] - b[s][0]) for s in steps]
    print(f"The {k}k head of {run}: the second head (the head box) against the first head (the trainer box).")
    print(f"Losses: {len(a)} and {len(b)} steps, {len(steps)} common. The same count of windows read at each step: "
          f"{all(a[s][1] == b[s][1] for s in steps)}.")
    print(f"  first loss {a[1][0]:.6f} and {b[1][0]:.6f}. |difference|: mean {statistics.mean(diff):.6f}, median "
          f"{statistics.median(diff):.6f}, max {max(diff):.6f}.")
    last = steps[-1000:]
    print(f"  mean loss of the last 1,000 steps: {statistics.mean(a[s][0] for s in last):.6f} and "
          f"{statistics.mean(b[s][0] for s in last):.6f}.")
    worst = 0.0
    for label, name in (("b4", "full context"), ("b4_c1024", "--context 1024")):
        (ga, ca), (gb, cb) = score(first, k, label, sha), score(second, k, label, sha)
        for x, limit in NOISE.items():
            d = round(gb[x] - ga[x], 4)
            worst = max(worst, abs(d) / limit)
            print(f"Score, {name}, {x}: first {ga[x]:.4f}, second {gb[x]:.4f}, difference {d:+.4f} "
                  f"({abs(d) / limit:.0%} of the threshold {limit}).")
        big = max(ca, key=lambda c: abs(cb[c] / ca[c] - 1))
        print(f"  largest change of one configuration of {len(ca)} (Relative): {big} {ca[big]:.4f} to {cb[big]:.4f}.")
    verdict = "PASS" if worst <= 0.5 else "ASK (between half and the whole threshold)" if worst <= 1 else "FAIL"
    print(f"Parity check (each difference at most half of its threshold): {verdict}.")
    return 0 if worst <= 0.5 else 1


if __name__ == "__main__":
    sys.exit(main())
