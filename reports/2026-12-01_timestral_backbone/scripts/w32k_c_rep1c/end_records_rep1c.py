"""cf#513, 2026-12-21 (runner 2): end_records_fb32.py of w32k_fb32 for the elisa run of run_w32k_c_rep1c_elisa_brief.md.
results/<run>/end_record.txt from the elisa run folder: the last step, the end of supervise.sh, the starts, the median rate
of the log lines of train.log before and after the outage of 2026-12-21 (the link changed, rep1c_stop_table.py: OUTAGE),
the last loss, ema_tau and rep_w of the losses CSV at the steps 1, 40,000 and 80,000, the line of the outage, and the S3
lines (s3_record.tsv: the 80k pair, the _final files, the logs). It copies the losses CSV (gzip), train.log,
supervise.log, stop_at.log, oom_guard.log and net.tsv (gzip) to the results folder.
    python3 end_records_rep1c.py [--out <end_record.txt>] [--results <results folder of the run>]
"""
import argparse
import csv
import gzip
import re
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rep1c_stop_table import OUTAGE  # noqa: E402

CF = Path("/home/jupyter/cf_runs/cf-513")
RUN = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
SRC = CF / "elisa_train" / RUN
DST = CF / "runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results" / RUN
SPLIT = 10600   # the first log line after the outage: the steps before it read the 100 Mb/s link, the later steps 1 Gb/s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--results", default=str(DST))
    a = p.parse_args()
    dst = Path(a.results)
    (dst / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("train.log", "supervise.log", "stop_at.log", "oom_guard.log"):
        shutil.copy2(SRC / "logs" / name, dst / "logs" / name)
    with (SRC / "logs" / "net.tsv").open("rb") as f, gzip.open(dst / "logs" / "net.tsv.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    csv_path = SRC / "checkpoints" / f"{RUN}_losses.csv"
    with csv_path.open("rb") as f, gzip.open(dst / f"{RUN}_losses.csv.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    rows = {int(r["step"]): r for r in csv.DictReader(csv_path.open())}
    last = max(rows)
    train = (SRC / "logs" / "train.log").read_text()
    lines = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^\[ *(\d+)\] .* ([0-9.]+) steps/s", train, re.M)]
    before = [r for s, r in lines if s < SPLIT]
    after = [r for s, r in lines if s > SPLIT]
    sup = (SRC / "logs" / "supervise.log").read_text().strip().splitlines()
    starts = sum(1 for line in sup if " start " in line and " of " in line)
    ends = [line for line in sup if "ended with code" in line]
    end = ends[-1] if ends else "no end line of the trainer"
    s3 = [line.split("\t") for line in (SRC / "s3_record.tsv").read_text().splitlines() if line.strip()]
    keys = {k.rsplit("/", 2)[-2] + "/" + k.rsplit("/", 1)[1] for _, k, _, _ in s3}
    pair80 = [f"ckpt/{RUN}_80k.pth", f"ckpt/{RUN}_80k_optimizer.pth"]
    finals = sorted(k for k in keys if re.fullmatch(r"ckpt/" + re.escape(RUN) + r"(_r\d+)?_final(_optimizer)?\.pth", k))
    logs = [f"logs/{n}" for n in (f"{RUN}_losses.csv", "train.log", "supervise.log", "stop_at.log")]
    ema = ", ".join(f"{float(rows[k]['ema_tau']):.10f} at step {k:,}" for k in (1, 40000, 80000) if k in rows)
    text = (f"The end of {RUN} (cf#513) on elisa, GPU 0\n\n"
            f"The trainer: step {last:,}; {end.split(' supervise: ')[0]} supervise.sh: \"{end.split(' supervise: ')[-1]}\"; "
            f"{starts} start(s) of start 2 (start 1 ran out of memory at step 2: start_record.txt). The median rate of "
            f"the log lines of train.log: {statistics.median(before):.2f} steps/s before step {SPLIT:,} ({len(before)} "
            f"lines, the 100 Mb/s link of elisa, the Hub stream is the limit), {statistics.median(after) if after else 0:.2f}"
            f" steps/s after it ({len(after)} lines, the 1 Gb/s link from 11:38 UTC, 2026-12-21, the GPU is the limit). "
            f"The last loss: {float(rows[last]['loss']):.2f}. stop_at.sh wrote the stop file after the 80k save "
            "(logs/stop_at.log).\n"
            f"The EMA ramp: ema_tau of the losses CSV is {ema}; rep_w {rows[last].get('rep_w')} at step {last:,}.\n"
            f"{OUTAGE}\n"
            f"S3 (s3://model.artifacts/manual/cf_runs/cf-513/{RUN}/, s3_record.tsv, ETag = MD5): the 80k pair "
            f"{sum(k in keys for k in pair80)} of 2, the _final files {len(finals)}, the losses CSV, train.log, "
            f"supervise.log and stop_at.log {sum(k in keys for k in logs)} of 4 under logs/. Here: logs/ and the losses "
            "CSV in gzip. The S3 check of the trainer files: s3_trainer_check.txt (end_s3_rep1c.py check). The heads and "
            "the scores of this run: the box cf-513ar.\n")
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
