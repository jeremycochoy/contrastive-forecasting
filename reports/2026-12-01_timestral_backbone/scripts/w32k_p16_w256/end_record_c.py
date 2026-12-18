"""cf#513, 2026-12-18: results/<run C>/end_record.txt (end_records.py for the 2 parts of run C): part 1 on cf-513an GPU 0 (steps 1
to 50,200, the box failed), part 2 on cf-513ap GPU 1 (the resume from the 50k pair to step 80,000). From the elisa copies: the
losses CSVs, train.log, supervise.log, the event lines and the S3 lines of the logs. It also copies the 2 losses CSVs (gzip) and the
logs of each part to the results folder.
    python3 end_record_c.py
"""
import csv
import gzip
import re
import shutil
import statistics
from pathlib import Path

CF = Path("/home/jupyter/cf_runs/cf-513")
W = CF / "w32k_p16"
RUN = "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k"
E = CF / "runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results" / RUN
src = CF / RUN
for part, folder in (("cf-513an", "logs_box_cf-513an"), ("cf-513ap", "logs_box")):
    (E / f"logs_box_{part}").mkdir(parents=True, exist_ok=True)
    for name in ("train.log", "supervise.log", "stop_at.log"):
        if (src / folder / name).exists():
            shutil.copy2(src / folder / name, E / f"logs_box_{part}" / name)
for name in (f"{RUN}_losses.csv", f"{RUN}_r2_losses.csv"):
    with (src / "checkpoints" / name).open("rb") as f, gzip.open(E / f"{name}.gz", "wb") as g:
        shutil.copyfileobj(f, g)
p1 = {int(r["step"]): r for r in csv.DictReader((src / "checkpoints" / f"{RUN}_losses.csv").open())}
p2 = {int(r["step"]): r for r in csv.DictReader((src / "checkpoints" / f"{RUN}_r2_losses.csv").open())}
rates = lambda t: [float(m.group(1)) for m in re.finditer(r"^\[ *\d+\] .* ([0-9.]+) steps/s", t, re.M)]
r1 = rates((src / "logs_box_cf-513an" / "train.log").read_text())
r2 = rates((src / "logs_box" / "train.log").read_text())
end2 = [l for l in (src / "logs_box" / "supervise.log").read_text().splitlines() if "ended with code" in l][-1]
ev = (W / "logs" / "events.log").read_text().splitlines()
copy = [l for l in ev if f"RUN END IN S3 {RUN}" in l]
s3 = [l for l in (W / "logs" / "logs_to_s3.log").read_text().splitlines() if f"/{RUN}/logs/" in l and "ETag = md5" in l]
ema = lambda rows, ks: ", ".join(f"{float(rows[k]['ema_tau']):.10f} at step {k:,}" for k in ks if k in rows)
last = max(p2)
text = (f"The end of {RUN} (cf#513), in 2 parts\n\n"
        f"Part 1: cf-513an GPU 0, steps 1 to {max(p1):,} (the losses CSV). GPU 1 of the box failed at about 20:32 UTC; the trainer wrote "
        f"its last line at 20:51:11 UTC and hung. Its last save: 50k (in S3). The median rate of its {len(r1)} log lines: "
        f"{statistics.median(r1):.2f} steps/s.\n"
        f"Part 2: cf-513ap GPU 1, the resume from the 50k pair (resume_record.txt), steps {min(p2):,} to {last:,}; "
        f"{end2.split(' supervise: ')[0]} supervise.sh: \"{end2.split(' supervise: ')[1]}\". The median rate of its {len(r2)} log lines: "
        f"{statistics.median(r2):.2f} steps/s. The last loss: {float(p2[last]['loss']):.2f}. stop_at.sh wrote the stop file after the 80k "
        f"save (logs_box_cf-513ap/stop_at.log). Steps 50,001 to {max(p1):,} of part 1 are lost (no save).\n"
        f"The EMA ramp: ema_tau is {ema(p1, (1, 40000))} (part 1) and {ema(p2, (50001, 80000))} (part 2); rep_w {p2[last].get('rep_w')}.\n"
        f"S3: {copy[-1][21:] if copy else 'no end copy line'} (the _final files of the resume: <run>_r2_final*.pth). The logs: {len(s3)} files "
        "with ETag = md5 (part 2 under <run>/logs/, part 1 under <run>/logs/cf-513an/). Here: logs_box_cf-513an/, logs_box_cf-513ap/ and "
        "the 2 losses CSVs in gzip.\n")
(E / "end_record.txt").write_text(text)
print(text)
