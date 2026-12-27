"""cf#528 run 3c (run_brief_r3c.md, "The early checks and the scores" 1, and the check_early.py of runs 3 and 3b): the loss terms of
run 3c at the 1k and the 5k checks, beside those of run 3b and of [S64], and the step rate. The means over the 100 steps that
end at each step of STEPS, the values at step 1 (the same weights and the same first batch: l_align, sigreg_e and
sigreg_residual equal those of run 3b, and sigreg_t and sigreg_batch read sphere(h) in run 3c), and the rows of the stream at the
last step. A term is shown only for the runs that have it: sigreg_t, sigreg_batch and sigreg_residual (runs 3c and 3b).
sigreg_h of [S64] is not a term of run 3c.
    python3 check_early.py <last step> <run 3c CSV> <run 3c train.log> <run 3b CSV> <run 3b train.log> <[S64] CSV.gz> \
        <[S64] train.log>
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


def main(last, r3c_csv, r3c_log, r3b_csv, r3b_log, s64_csv, s64_log):
    last = int(last)
    runs = {"run 3c": rows(r3c_csv, last), "run 3b": rows(r3b_csv, last), "[S64]": rows(s64_csv, last)}
    new = runs["run 3c"]
    print(f"run 3c: {max(new)} steps in the CSV (the check at step {last}); columns: {','.join(new[1].keys())}")
    steps = [s for s in (100, 500, 1000, 2000, 3000, 4000, 5000) if s <= last]
    terms = ("l_align", "sigreg_e", "sigreg_t", "sigreg_batch", "sigreg_residual")
    print("the mean of the 100 steps that end at each step; the runs that have the term: run 3c / run 3b / [S64]")
    for t in terms:
        have = [n for n in ("run 3c", "run 3b", "[S64]") if t in runs[n][1]]
        print(f"  {t} ({' / '.join(have)}):")
        for s in steps:
            print(f"    {s:>5}: " + " / ".join(f"{mean(runs[n], s, t):9.4f}" for n in have))
    print("step 1 (the same weights, the same first batch):")
    for t in ("l_align", "sigreg_e"):
        a = float(new[1][t])
        print(f"  {t}: run 3c {a:.6f}; " + ", ".join(f"{n} {float(runs[n][1][t]):.6f}" for n in ("run 3b", "[S64]")))
    for t in ("sigreg_t", "sigreg_batch", "sigreg_residual"):
        print(f"  {t}: run 3c {float(new[1][t]):.6f}; run 3b {float(runs['run 3b'][1][t]):.6f}")
    for k in ("hf_rows_consumed", "synth_rows_consumed"):
        print(f"  {k} at step {last}: " + ", ".join(f"{n} {runs[n][last][k]}" for n in runs if last in runs[n]))
    print(f"  mixup_applied (sum of steps 1 to {last}): " + ", ".join(
        f"{n} {sum(int(r['mixup_applied']) for r in runs[n].values())}" for n in runs))
    bad = [s for s in new for t in ("loss",) + terms if t in new[s] and not re.fullmatch(r"-?[0-9.]+(e[-+]?\d+)?", new[s][t] or "0")]
    print(f"  steps of run 3c with a value that is not a finite number: {sorted(set(bad))[:10] or 'none'}")
    print(f"  sigreg_h in the run-3c CSV: {'yes' if 'sigreg_h' in new[1] else 'no'}")
    lo = max(0, last - 1000)
    out = []
    for n, log in (("run 3c", r3c_log), ("run 3b", r3b_log), ("[S64]", s64_log)):
        r, m = rates(log, lo, last)
        out.append(f"{n} {r:.2f} ({m} lines)")
    print(f"the step rate, mean of the log lines of steps {lo + 1:,} to {last:,} (steps/s): " + "; ".join(out)
          + " (run 3c and run 3b: cf-528d RTX 5090; [S64]: elisa RTX 4090, the Hub stream)")


if __name__ == "__main__":
    main(*sys.argv[1:8])
