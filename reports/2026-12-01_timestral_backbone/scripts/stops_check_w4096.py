"""The stops of the 2 window 4,096 runs (runs 5 and 6, runner round 6 of #513). It reads only the files of
results/run5 and results/run6, and checks:

1. The trainer stopped right after its 80k save: the stop_at.log line, the end of supervise_fast.log, the last step
   of the _r2 losses file (80000), and the newest backbone in the S3 record (_r2_80k.pth).
2. Each scored stop (10k, 25k, 50k, 75k) has its head and its 2 B4 scores: the "head done" line of the head
   follower, the head final in the S3 record, the head losses file (30,000 steps), and for the full context and
   --context 1024 one score folder eval/<k>k/<label>_<sha8>/ whose summary.txt gives the GM values of the STOP line
   of the score loop. The "try" line of that score names the save and the head of the stop.

    python3 stops_check_w4096.py > ../results/stops_check_w4096.txt   # from scripts/

Exit code 1 when a check fails.
"""
import gzip
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
RUNS = [("run5", "timestral_w4096_align", "L_align, horizons 1 to 32, window 4,096"),
        ("run6", "timestral_w4096_tau03", "Contrastive loss tau 0.3, horizons 1 to 32, window 4,096")]
STOPS = [10, 25, 50, 75]
STOP_K = 80
HEAD_STEPS = 30000
LABELS = [("b4", ""), ("b4_c1024", " --context 1024")]
problems = []


def check(ok, text):
    if not ok:
        problems.append(text)
    return ok


def last_step(path):
    with gzip.open(path, "rt") as f:
        lines = f.read().splitlines()
    return int(lines[-1].split(",", 1)[0]), len(lines) - 1


def gm(text):
    m = re.search(r"GM-MASE \((\d+) configs\): ([0-9.]+)", text)
    c = re.search(r"GM-CRPS \((\d+) configs\): ([0-9.]+)", text)
    return float(m.group(2)), float(c.group(2)), int(m.group(1))


def main():
    for folder, run, name in RUNS:
        d = EXP / "results" / folder
        logs = "\n".join((d / "logs" / n).read_text() for n in ("stop_at.log", "supervise_fast.log"))
        record = [line.split("\t")[1].strip() for line in (d / "s3_box_record.tsv").read_text().splitlines() if "\t" in line]
        print(f"{run} ({name})")
        stop = re.search(rf"stop_at: ({run}_r2_{STOP_K}k\.pth and its optimizer file load \(step {STOP_K}000\).*)", logs)
        check(stop is not None, f"{run}: no stop_at line of the {STOP_K}k save")
        ended = "the trainer ended with code 143" in logs and "supervise: stop file, end" in logs
        check(ended, f"{run}: supervise_fast.log does not end with the stop file")
        step, rows = last_step(d / f"{run}_r2_losses.csv.gz")
        check(step == STOP_K * 1000, f"{run}: the last step of the _r2 losses file is {step}")
        backbones = [k for k in record if re.fullmatch(rf".*/ckpt/{run}(_r2)?_\d+k\.pth", k)]
        newest = max(backbones, key=lambda k: int(re.search(r"_(\d+)k\.pth$", k).group(1)))
        check(newest.endswith(f"{run}_r2_{STOP_K}k.pth"), f"{run}: the newest backbone in S3 is {newest}")
        optimizers = sorted(k.rsplit("/", 1)[1] for k in record if k.endswith(f"_r2_{STOP_K}k_optimizer.pth"))
        check(len(optimizers) == 1, f"{run}: the {STOP_K}k optimizer file is not in the S3 record")
        print(f"  stop: stop_at.log: {stop.group(1) if stop else 'MISSING'}")
        print(f"  stop: supervise_fast.log ends with the stop file: {ended}; the _r2 losses file ends at step {step}")
        print(f"  stop: newest backbone in S3 {newest.rsplit('/', 1)[1]}, with {optimizers}; no head and no score "
              f"at {STOP_K}k (the stop save)")
        heads_log = "\n".join(p.read_text() for p in sorted((d / "logs").glob("follow_heads*.log")))
        scores_log = "\n".join(p.read_text() for p in sorted((d / "logs").glob("score_loop*.log")))
        print(f"  {'stop':>4}  {'head final (in S3)':<52} {'head steps':>10}  {'label':<9} {'code':<8}  "
              f"{'GM-MASE':>7} {'GM-CRPS':>7} {'configs':>7}")
        for k in STOPS:
            done = re.findall(rf"heads: {k}k: head done: \S+/({run}(?:_r2)?_{k}k_resblock_final\.pth)", heads_log)
            head = done[-1] if done else "MISSING"
            check(bool(done), f"{run} {k}k: no head done line")
            in_s3 = any(r.endswith(f"/heads/{head}") for r in record)
            check(in_s3, f"{run} {k}k: {head} not in the S3 record")
            losses = d / "heads" / head.replace("_final.pth", "_losses.csv.gz")
            steps = last_step(losses)[0] if losses.exists() else 0
            check(steps == HEAD_STEPS, f"{run} {k}k: head losses file ends at step {steps}")
            for label, flag in LABELS:
                found = [p for p in (d / "eval" / f"{k}k").glob(f"{label}_*") if re.fullmatch(rf"{label}_[0-9a-f]{{8}}", p.name)]
                if not check(len(found) == 1, f"{run} {k}k {label}: {len(found)} score folders"):
                    continue
                sha = found[0].name.rsplit("_", 1)[1]
                mase, crps, n = gm((found[0] / "summary.txt").read_text())
                stop_line = re.findall(rf"STOP {k}k {label} {sha}: (GM-MASE.*)", scores_log)
                check(bool(stop_line) and gm(stop_line[-1]) == (mase, crps, n), f"{run} {k}k {label}: summary.txt != STOP line")
                tries = re.findall(rf"{k}k {label} {sha}: try \d+: score\.py --backbone (\S+) --head (\S+) +(.*?)--out", scores_log)
                ok = bool(tries) and tries[-1][1].endswith("/" + head) and tries[-1][2].strip() == flag.strip() and \
                    re.search(rf"/{run}(?:_r2)?_{k}k\.pth$", tries[-1][0]) is not None
                check(ok, f"{run} {k}k {label}: the score line does not name the save, the head and the context of the stop")
                check(n == 97 and (found[0] / "all_results.csv").exists() and (found[0] / "score.log").exists(),
                      f"{run} {k}k {label}: not 97 configurations, or a file is missing")
                print(f"  {k:>3}k  {head + (' yes' if in_s3 else ' NO'):<52} {steps:>10}  {label:<9} {sha:<8}  "
                      f"{mase:7.4f} {crps:7.4f} {n:>7}")
        print()
    print("ALL CHECKS PASS" if not problems else "PROBLEMS:\n" + "\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
