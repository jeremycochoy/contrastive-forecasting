"""cf#513, 2026-12-22: end_records_av.py for the runs of cf-513av (and cf-513bb, cf-513bc) with a resume. results/<run>/end_record.txt from
the elisa copies: the last step, the end of supervise.sh (the exit code), the starts (supervise_r1.log of the first part and supervise.log
of the resume), the median rate of the log lines of train.log, the last loss, ema_tau and rep_w of the losses CSVs at the steps 1, 40,000
and 80,000 (the first part <run>_losses.csv and the resume <run>_r2_losses.csv: the rows of the resume replace those of the first part
from the step of the resume), and the S3 lines (the end copy, logs_to_s3_av.py). It also copies the losses CSVs (gzip) and train.log,
supervise_r1.log, supervise.log and stop_at.log to the results folder.
    python3 end_records2_av.py <run>:<box>:<GPU> [...]
"""
import csv
import gzip
import re
import shutil
import statistics
import sys
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
W = CF / "runner/box_av"
E = CF / "runner/wt_box_av/reports/2026-12-01_timestral_backbone/results"

for spec in sys.argv[1:]:
    run, box, gpu = spec.split(":")
    src, dst = CF / run, E / run
    (dst / "logs_box").mkdir(parents=True, exist_ok=True)
    for name in ("train.log", "supervise_r1.log", "supervise.log", "stop_at.log"):
        if (src / "logs_box" / name).is_file():
            shutil.copy2(src / "logs_box" / name, dst / "logs_box" / name)
    for p in W.glob(f"logs/end_copy_{run}.log"):
        shutil.copy2(p, dst / "logs_box" / p.name)
    rows, parts = {}, []
    for csv_path in sorted((src / "checkpoints").glob(f"{run}*_losses.csv")):
        if not re.fullmatch(re.escape(run) + r"(_r\d+)?_losses\.csv", csv_path.name):
            continue
        with csv_path.open("rb") as f, gzip.open(dst / f"{csv_path.name}.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        part = {int(r["step"]): r for r in csv.DictReader(csv_path.open())}
        if not part:   # 2026-12-23: a start that failed before its first step (the GRU _r4 on cf-513bc)
            parts.append(f"{csv_path.name}: no row")
            continue
        parts.append(f"{csv_path.name}: steps {min(part):,} to {max(part):,}")
        rows.update(part)   # the files sort as <run>_losses.csv, then <run>_r2_losses.csv: the resume replaces
    last = max(rows)
    train = (src / "logs_box" / "train.log").read_text()
    rates = [float(m.group(1)) for m in re.finditer(r"^\[ *\d+\] .* ([0-9.]+) steps/s", train, re.M)]
    sup = []
    for name in ("supervise_r1.log", "supervise.log"):
        if (src / "logs_box" / name).is_file():
            sup += (src / "logs_box" / name).read_text().strip().splitlines()
    starts = sum(1 for line in sup if " start " in line and " of " in line)
    end = [line for line in sup if "ended with code" in line][-1]
    events = (W / "logs" / "events.log").read_text().splitlines()
    copy = [line for line in events if f"RUN END IN S3 {run}" in line]
    s3log = W / "logs" / "logs_to_s3_av.log"
    s3 = [line for line in (s3log.read_text().splitlines() if s3log.is_file() else []) if f"/{run}/logs/" in line]
    ema = ", ".join(f"{float(rows[k]['ema_tau']):.10f} at step {k:,}" for k in (1, 40000, 80000) if k in rows)
    rep = ", ".join(f"{float(rows[k]['rep_w']):g} at step {k:,}" for k in (1, 40000, 80000) if k in rows and "rep_w" in rows[k])
    resumed = [line for line in train.splitlines() if line.startswith("resumed ")]
    text = (f"The end of {run} (cf#513) on {box}, GPU {gpu}\n\n"
            f"The trainer: step {last:,} (the end of its D2Z schedule); {end.split(' supervise: ')[0]} supervise.sh: "
            f"\"{end.split(' supervise: ')[1]}\"; {starts} start(s) of supervise.sh (start_record.txt"
            + (", resume_record.txt" if resumed else "") + f"). The losses CSVs: {'; '.join(parts)}."
            + (f" The resume: \"{resumed[-1]}\"." if resumed else "")
            + f" The median rate of the {len(rates)} log lines of train.log is {statistics.median(rates):.2f} steps/s. The last loss: "
            f"{float(rows[last]['loss']):.2f}. stop_at.sh wrote the stop file after the 80k save (logs_box/stop_at.log).\n"
            f"The EMA ramp: ema_tau of the losses CSVs is {ema}. rep_w of the losses CSVs: {rep or 'no column'}.\n"
            f"S3: {copy[-1][21:] if copy else 'no end copy line'}. The losses CSVs, train.log, the supervise logs and stop_at.log are in S3 "
            f"under <run>/logs/ ({sum(1 for line in s3 if 'ETag = md5' in line)} files with ETag = md5, logs_to_s3_av.py) and here "
            "(logs_box/, the losses CSVs in gzip).\n")
    (dst / "end_record.txt").write_text(text)
    print(text)
