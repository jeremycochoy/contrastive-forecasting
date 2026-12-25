"""cf#528 run 3 (run_brief_r3.md, "The early checks and the scores" 1, from check_2k.py of run 2): the loss terms of run 3 at the 1k
and the 5k checks, beside those of runs 1 and 2 and of [S64], and the step rate. The means over the 100 steps that end at each
step of STEPS, the values at step 1 (the same weights and the same first batch: l_align and sigreg_e equal those of run 1),
and the rows of the stream at the last step. A term is shown only for the runs that have it: sigreg_t (runs 1 and 3),
sigreg_batch (runs 2 and 3), sigreg_residual (run 3). sigreg_h of [S64] and runs 1 and 2 is not a term of run 3.
    python3 check_early.py <last step> <run 3 CSV> <run 3 train.log> <run 1 CSV.gz> <run 1 train.log> <run 2 CSV(.gz)> \
        <run 2 train.log> <[S64] CSV.gz> <[S64] train.log>
"""
import csv
import gzip
import re
import statistics
import sys


def rows(path, last):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return {int(r["step"]): r for r in csv.DictReader(f) if int(r["step"]) <= last}


def mean(rs, end, k):
    v = [float(rs[s][k]) for s in range(end - 99, end + 1) if s in rs and rs[s].get(k) not in (None, "")]
    return statistics.fmean(v) if len(v) == 100 else float("nan")


def rates(log, lo, hi):
    v = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^\[ *(\d+)\] loss=\S+\s+lr=\S+\s+([0-9.]+) steps/s",
                                                                   open(log).read(), re.M)]
    v = [r for s, r in v if lo < s <= hi]
    return (statistics.fmean(v), len(v)) if v else (float("nan"), 0)


def main(last, r3_csv, r3_log, r1_csv, r1_log, r2_csv, r2_log, s64_csv, s64_log):
    last = int(last)
    runs = {"run 3": rows(r3_csv, last), "run 1": rows(r1_csv, last), "run 2": rows(r2_csv, last), "[S64]": rows(s64_csv, last)}
    new = runs["run 3"]
    print(f"run 3: {max(new)} steps in the CSV (the check at step {last}); columns: {','.join(new[1].keys())}")
    steps = [s for s in (100, 500, 1000, 2000, 3000, 4000, 5000) if s <= last]
    terms = ("l_align", "sigreg_e", "sigreg_t", "sigreg_batch", "sigreg_residual")
    print("the mean of the 100 steps that end at each step; the runs that have the term: run 3 / run 1 / run 2 / [S64]")
    for t in terms:
        have = [n for n in ("run 3", "run 1", "run 2", "[S64]") if t in runs[n][1]]
        print(f"  {t} ({' / '.join(have)}):")
        for s in steps:
            print(f"    {s:>5}: " + " / ".join(f"{mean(runs[n], s, t):9.4f}" for n in have))
    print("step 1 (the same weights, the same first batch):")
    for t in ("l_align", "sigreg_e"):
        a = float(new[1][t])
        print(f"  {t}: run 3 {a:.6f}; " + ", ".join(f"{n} {float(runs[n][1][t]):.6f}" for n in ("run 1", "run 2", "[S64]")))
    for t in ("sigreg_t", "sigreg_batch", "sigreg_residual"):
        print(f"  {t}: run 3 {float(new[1][t]):.6f}")
    for k in ("hf_rows_consumed", "synth_rows_consumed"):
        print(f"  {k} at step {last}: " + ", ".join(f"{n} {runs[n][last][k]}" for n in runs if last in runs[n]))
    print(f"  mixup_applied (sum of steps 1 to {last}): " + ", ".join(
        f"{n} {sum(int(r['mixup_applied']) for r in runs[n].values())}" for n in runs))
    bad = [s for s in new for t in ("loss",) + terms if t in new[s] and not re.fullmatch(r"-?[0-9.]+(e[-+]?\d+)?", new[s][t] or "0")]
    print(f"  steps of run 3 with a value that is not a finite number: {sorted(set(bad))[:10] or 'none'}")
    print(f"  sigreg_h in the run-3 CSV: {'yes' if 'sigreg_h' in new[1] else 'no'}")
    lo = max(0, last - 1000)
    out = []
    for n, log in (("run 3", r3_log), ("run 1", r1_log), ("run 2", r2_log), ("[S64]", s64_log)):
        r, m = rates(log, lo, last)
        out.append(f"{n} {r:.2f} ({m} lines)")
    print(f"the step rate, mean of the log lines of steps {lo + 1:,} to {last:,} (steps/s): " + "; ".join(out)
          + " (run 3 and run 2: cf-528b RTX PRO 6000; run 1: cf-528a RTX 5090; [S64]: elisa RTX 4090, the Hub stream)")


if __name__ == "__main__":
    main(*sys.argv[1:10])
