"""cf#528 (run_brief_r1.md, "The 2,000-step check"): the loss terms of the new run (loss, l_align, sigreg_e, sigreg_h,
sigreg_t) beside those of [S64] at the same steps, and the step rate. The means over the 100 steps that end at each step of
STEPS (one step is noisy), the value at step 1 (the same weights and the same first batch: the terms of the student are the
same, the teacher at step 1 is a copy of the student), and the rows of the stream at step 2,000.
    python3 check_2k.py <new losses CSV> <new train.log> <[S64] losses CSV.gz> <[S64] train.log>
"""
import csv
import gzip
import re
import statistics
import sys

STEPS = (100, 500, 1000, 1500, 2000)
TERMS = ("loss", "l_align", "sigreg_e", "sigreg_h", "sigreg_t")


def rows(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return {int(r["step"]): r for r in csv.DictReader(f) if int(r["step"]) <= 2000}


def mean(rs, end, k):
    v = [float(rs[s][k]) for s in range(end - 99, end + 1) if s in rs and rs[s].get(k) not in (None, "")]
    return statistics.fmean(v) if len(v) == 100 else float("nan")


def rates(log, lo=1000, hi=2000):
    v = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^\[ *(\d+)\] loss=\S+\s+lr=\S+\s+([0-9.]+) steps/s",
                                                                   open(log).read(), re.M)]
    v = [r for s, r in v if lo < s <= hi]
    return (statistics.fmean(v), len(v)) if v else (float("nan"), 0)


def main(new_csv, new_log, old_csv, old_log):
    new, old = rows(new_csv), rows(old_csv)
    print(f"the new run: {max(new)} steps in the CSV; [S64]: {max(old)} steps (its steps 1 to 20,000 ran on elisa)")
    print("the mean of the 100 steps that end at each step (new / [S64]; sigreg_t: the new run only)")
    print(f"{'step':>6} " + " ".join(f"{t:>21}" for t in TERMS))
    for s in STEPS:
        cells = []
        for t in TERMS:
            a, b = mean(new, s, t), mean(old, s, t) if t != "sigreg_t" else float("nan")
            cells.append(f"{a:9.4f} / {b:9.4f}" if t != "sigreg_t" else f"{a:9.4f} / {'-':>9}")
        print(f"{s:>6} " + " ".join(f"{c:>21}" for c in cells))
    print("step 1 (the same weights, the same first batch):")
    for t in ("l_align", "sigreg_e", "sigreg_h"):
        a, b = float(new[1][t]), float(old[1][t])
        print(f"  {t}: new {a:.6f}, [S64] {b:.6f}, relative difference {abs(a - b) / abs(b):.2e}")
    print(f"  sigreg_t: new {float(new[1]['sigreg_t']):.6f}; loss: new {float(new[1]['loss']):.4f}, [S64] {float(old[1]['loss']):.4f}")
    for k in ("hf_rows_consumed", "synth_rows_consumed", "mixup_applied"):
        a = new[2000][k] if k != "mixup_applied" else sum(int(r[k]) for r in new.values())
        b = old[2000][k] if k != "mixup_applied" else sum(int(r[k]) for r in old.values())
        print(f"  {k}{' (sum of steps 1 to 2,000)' if k == 'mixup_applied' else ' at step 2,000'}: new {a}, [S64] {b}")
    bad = [s for s in new for t in TERMS if t in new[s] and not re.fullmatch(r"-?[0-9.]+(e-?\d+)?", new[s][t] or "0")]
    print(f"  steps of the new run with a value that is not a finite number: {sorted(set(bad))[:10] or 'none'}")
    r, n = rates(new_log)
    q, m = rates(old_log)
    print(f"the step rate, mean of the log lines of steps 1,001 to 2,000: new {r:.2f} steps/s ({n} lines, cf-528a RTX 5090, "
          f"the local copy); [S64] {q:.2f} steps/s ({m} lines, elisa RTX 4090, the Hub stream)")


if __name__ == "__main__":
    main(*sys.argv[1:5])
