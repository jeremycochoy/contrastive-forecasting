"""cf#513, 2026-12-21 (runner 2): the record of the elisa part of [C] + L_rep. The user (about 13:05 UTC): "You can move the
[C]+LRep on the box once the box is ready." Runner 2 stopped the elisa trainer right after its 25k save
(stop_after_25k.sh), and the box runner resumes the run from the 25k pair on cf-513ar. results/<run>/elisa_part_record.txt:
the starts, the median rate of the log lines of train.log before and after the outage (the link changed), the chunk
redraws (the line of the orchestrator and redraws.py of w32k_small), the stop, ema_tau and rep_w, the 25k pair on elisa
and in S3 (md5 = S3 ETag). It copies the losses CSV (gzip), train.log, supervise.log, stop_at.log, oom_guard.log,
stop_after_25k.log and net.tsv to the results folder.
    python3 elisa_part_record_rep1c.py [--out <elisa_part_record.txt>] [--results <results folder of the run>]
"""
import argparse
import csv
import gzip
import hashlib
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rep1c_stop_table import OUTAGE  # noqa: E402

CF = Path("/home/jupyter/cf_runs/cf-513")
W = CF / "w32k_c_rep1c"
RUN = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
SRC = CF / "elisa_train" / RUN
DST = CF / "runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results" / RUN
SPLIT = 10600   # the first log line after the outage: the steps before it read the 100 Mb/s link, the later steps 1 Gb/s
PREFIX = f"manual/cf_runs/cf-513/{RUN}/ckpt/"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--results", default=str(DST))
    a = p.parse_args()
    dst = Path(a.results)
    (dst / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("train.log", "supervise.log", "stop_at.log", "oom_guard.log"):
        shutil.copy2(SRC / "logs" / name, dst / "logs" / name)
    shutil.copy2(W / "logs" / "stop_after_25k.log", dst / "logs" / "stop_after_25k.log")
    shutil.copy2(SRC / "logs" / "net.tsv", dst / "logs" / "net.tsv")   # the start record has logs/net.tsv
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
    stop = [line[21:].replace("stop_after_25k: ", "") for line in (W / "logs" / "stop_after_25k.log").read_text().splitlines()
            if "SIGTERM to the trainer" in line or "the 25k pair loads" in line]
    redraws = subprocess.run([sys.executable, str(CF / "w32k_small" / "redraws.py"), str(SRC / "logs" / "train.log")],
                             capture_output=True, text=True).stdout.strip()
    s3 = {k: (int(size), etag) for _, k, size, etag in
          (line.split("\t") for line in (SRC / "s3_record.tsv").read_text().splitlines() if line.strip())}
    pair = []
    for n in (f"{RUN}_25k.pth", f"{RUN}_25k_optimizer.pth"):
        f = SRC / "checkpoints" / n
        h, held = md5(f), s3.get(PREFIX + n)
        same = held is not None and held == (f.stat().st_size, h)
        pair.append(f"  {n}: md5 {h}, {f.stat().st_size:,} bytes; S3 s3://model.artifacts/{PREFIX}{n}: "
                    + ("the same bytes (ETag = md5)" if same else "NOT THE SAME BYTES OR NOT IN S3"))
    ema = ", ".join(f"{float(rows[k]['ema_tau']):.10f} at step {k:,}" for k in (1, 25000) if k in rows)
    text = (f"The elisa part of {RUN} (cf#513): steps 1 to 25,000 on elisa GPU 0, then the box cf-513ar\n\n"
            f"The order: the user (2026-12-21, about 13:05 UTC): \"You can move the [C]+LRep on the box once the box is "
            "ready.\" The orchestrator: stop the elisa trainer right after its 25k save; the box runner resumes the run "
            "from the 25k pair on cf-513ar.\n"
            f"The starts on elisa: {starts} start of start 2 (2026-12-20 20:38 UTC; start 1 ran out of memory at step 2: "
            f"start_record.txt). The median rate of the log lines of train.log: {statistics.median(before):.2f} steps/s "
            f"before step {SPLIT:,} ({len(before)} lines, the 100 Mb/s link of elisa, the Hub stream is the limit), "
            f"{statistics.median(after):.2f} steps/s after it ({len(after)} lines, the 1 Gb/s link from 11:38 UTC, "
            "2026-12-21, the GPU is the limit).\n"
            f"{OUTAGE}\n{redraws}\n"
            f"The stop (stop_after_25k.sh, logs/stop_after_25k.log): {'; '.join(stop)}. The last step of the losses CSV "
            f"is {last:,}: the steps after 25,000 are in no save, and the box resumes from the 25k pair.\n"
            f"The EMA ramp: ema_tau of the losses CSV is {ema}; rep_w {rows[last].get('rep_w')}.\n"
            "The 25k pair (the resume point of the box):\n" + "\n".join(pair) + "\n"
            "Here: logs/ (train.log, supervise.log, stop_at.log, oom_guard.log, stop_after_25k.log, net.tsv) and "
            "the losses CSV in gzip.\n")
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
