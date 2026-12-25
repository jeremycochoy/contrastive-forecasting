"""cf#528 run 2 (run_brief_r2.md, "The early checks" 1, from check_2k.py of run 1): the loss terms of run 2 (l_align, sigreg_e,
sigreg_batch) beside those of run 1 and [S64] at the same steps, and the step rate. The means over the 100 steps that end at
each step of STEPS (one step is noisy), the values at step 1 (the same weights and the same first batch: the forward pass is
the same, thus l_align and sigreg_e are the same), and the rows of the stream at step 2,000. sigreg_batch has a higher floor
than sigreg_h (about 82 / N for N latents at width 64): the brief says not to compare the 2 values, thus it has no other column.
    python3 check_2k.py <run 2 losses CSV> <run 2 train.log> <run 1 losses CSV.gz> <run 1 train.log> <[S64] losses CSV.gz> <[S64] train.log>
"""
import csv
import gzip
import re
import statistics
import sys

STEPS = (100, 500, 1000, 1500, 2000)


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


def main(new_csv, new_log, r1_csv, r1_log, s64_csv, s64_log):
    new, r1, s64 = rows(new_csv), rows(r1_csv), rows(s64_csv)
    print(f"run 2: {max(new)} steps in the CSV; run 1: {max(r1)}; [S64]: {max(s64)} (its steps 1 to 20,000 ran on elisa)")
    print(f"the columns of the run-2 CSV: {','.join(new[1].keys())}")
    print("the mean of the 100 steps that end at each step (run 2 / run 1 / [S64]; sigreg_batch: run 2 only)")
    print(f"{'step':>6} {'l_align':>28} {'sigreg_e':>28} {'sigreg_batch':>13}")
    for s in STEPS:
        la = " / ".join(f"{mean(x, s, 'l_align'):8.4f}" for x in (new, r1, s64))
        se = " / ".join(f"{mean(x, s, 'sigreg_e'):8.4f}" for x in (new, r1, s64))
        print(f"{s:>6} {la:>28} {se:>28} {mean(new, s, 'sigreg_batch'):13.4f}")
    print("step 1 (the same weights, the same first batch):")
    for t in ("l_align", "sigreg_e"):
        a, b, c = float(new[1][t]), float(r1[1][t]), float(s64[1][t])
        print(f"  {t}: run 2 {a:.6f}, run 1 {b:.6f}, [S64] {c:.6f}; relative difference to run 1 {abs(a - b) / abs(b):.2e}, "
              f"to [S64] {abs(a - c) / abs(c):.2e}")
    print(f"  sigreg_batch: run 2 {float(new[1]['sigreg_batch']):.6f}; loss: run 2 {float(new[1]['loss']):.4f}, "
          f"run 1 {float(r1[1]['loss']):.4f}, [S64] {float(s64[1]['loss']):.4f}")
    for k in ("hf_rows_consumed", "synth_rows_consumed", "mixup_applied"):
        val = (lambda x: x[2000][k]) if k != "mixup_applied" else (lambda x: sum(int(r[k]) for r in x.values()))
        print(f"  {k}{' (sum of steps 1 to 2,000)' if k == 'mixup_applied' else ' at step 2,000'}: run 2 {val(new)}, "
              f"run 1 {val(r1)}, [S64] {val(s64)}")
    terms = ("loss", "l_align", "sigreg_e", "sigreg_batch")
    bad = [s for s in new for t in terms if t in new[s] and not re.fullmatch(r"-?[0-9.]+(e[-+]?\d+)?", new[s][t] or "0")]
    print(f"  steps of run 2 with a value that is not a finite number: {sorted(set(bad))[:10] or 'none'}")
    absent = [t for t in ("sigreg_h", "sigreg_t") if t in new[1]]
    print(f"  sigreg_h or sigreg_t in the run-2 CSV: {absent or 'none'}")
    r, n = rates(new_log)
    q, m = rates(r1_log)
    p, o = rates(s64_log)
    print(f"the step rate, mean of the log lines of steps 1,001 to 2,000: run 2 {r:.2f} steps/s ({n} lines, cf-528b RTX PRO 6000, "
          f"the local copy); run 1 {q:.2f} ({m} lines, cf-528a RTX 5090, the local copy); [S64] {p:.2f} ({o} lines, elisa "
          f"RTX 4090, the Hub stream)")


if __name__ == "__main__":
    main(*sys.argv[1:7])
