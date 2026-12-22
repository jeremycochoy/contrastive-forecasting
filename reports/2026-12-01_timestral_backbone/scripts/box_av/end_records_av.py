"""cf#513, 2026-12-22: end_records_as.py of box_as for [F] and [F+Lrep] on cf-513av (W = runner/box_av, the worktree wt_box_av, the box
label, logs/logs_to_s3_av.log). The text of end_records_as.py: end_records_ar.py of box_ar for the 2 sphere runs on cf-513as (W =
runner/box_as, the worktree wt_box_as, the box label, logs/logs_to_s3_as.log, rep_w of the align loss). The text of end_records_ar.py:
end_records_fb32.py of w32k_fb32 for blue and orange on cf-513ar. The text of 2026-12-18:
end_records.py of w32k_p16 for the fb32 run on cf-513aq (W = w32k_fb32, the box label, logs/logs_to_s3_aq.log). The text of end_records.py: end_records.py of w32k_ramp for cf-513an. results/<run>/end_record.txt of the runs (as end_record.txt of the 8k EMA-ramp runs), from the
elisa copies: the last step, the end of supervise.sh (the exit code), the median rate of the log lines of train.log, the last
loss, ema_tau and rep_w of the losses CSV at the steps 1, 40,000 and 80,000, and the S3 lines (the end copy, logs_to_s3.py).
It also copies the losses CSV (gzip) and train.log, supervise.log and stop_at.log to the results folder.
    python3 end_records.py <run>:<GPU> [...]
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
    run, gpu = spec.split(":")
    src, dst = CF / run, E / run
    (dst / "logs_box").mkdir(parents=True, exist_ok=True)
    for name in ("train.log", "supervise.log", "stop_at.log"):
        shutil.copy2(src / "logs_box" / name, dst / "logs_box" / name)
    for p in W.glob(f"logs/end_copy_{run}.log"):
        shutil.copy2(p, dst / "logs_box" / p.name)
    csv_path = src / "checkpoints" / f"{run}_losses.csv"
    with csv_path.open("rb") as f, gzip.open(dst / f"{run}_losses.csv.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    rows = {int(r["step"]): r for r in csv.DictReader(csv_path.open())}
    last = max(rows)
    train = (src / "logs_box" / "train.log").read_text()
    rates = [float(m.group(1)) for m in re.finditer(r"^\[ *\d+\] .* ([0-9.]+) steps/s", train, re.M)]
    sup = (src / "logs_box" / "supervise.log").read_text().strip().splitlines()
    starts = sum(1 for line in sup if " start " in line and " of " in line)
    end = [line for line in sup if "ended with code" in line][-1]
    copy = [line for line in (W / "logs" / "events.log").read_text().splitlines() if f"RUN END IN S3 {run}" in line]
    s3 = [line for line in (W / "logs" / "logs_to_s3_av.log").read_text().splitlines() if f"/{run}/logs/" in line]
    ema = ", ".join(f"{float(rows[k]['ema_tau']):.10f} at step {k:,}" for k in (1, 40000, 80000) if k in rows)
    rep = ", ".join(f"{float(rows[k]['rep_w']):g} at step {k:,}" for k in (1, 40000, 80000) if k in rows and "rep_w" in rows[k])
    text = (f"The end of {run} (cf#513) on cf-513av, GPU {gpu}\n\n"
            f"The trainer: step {last:,} (the end of its D2Z schedule); {end.split(' supervise: ')[0]} supervise.sh: "
            f"\"{end.split(' supervise: ')[1]}\"; {starts} start(s) (start_record.txt). The median rate of the "
            f"{len(rates)} log lines of train.log is {statistics.median(rates):.2f} steps/s. The last loss: "
            f"{float(rows[last]['loss']):.2f}. stop_at.sh wrote the stop file after the 80k save (logs_box/stop_at.log).\n"
            f"The EMA ramp: ema_tau of the losses CSV is {ema}. rep_w of the losses CSV: {rep}.\n"
            f"S3: {copy[-1][21:] if copy else 'no end copy line'}. The losses CSV, train.log, supervise.log and stop_at.log "
            f"are in S3 under <run>/logs/ ({sum(1 for line in s3 if 'ETag = md5' in line)} of 4 with ETag = md5, "
            "logs_to_s3_av.py) and here (logs_box/, the losses CSV in gzip). The S3 complete check: s3_complete_check.txt.\n")
    (dst / "end_record.txt").write_text(text)
    print(text)
