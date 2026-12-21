"""cf#513, 2026-12-21 (runner 2): elisa_part_record_rep1c.py of w32k_c_rep1c for a small run (TAG S64S or S128S) that moves
to a box. The user (relayed at about 15:55 UTC): "TImestral and contrastive go on their boxes, not here if you need
compute." Runner 2 stopped the elisa trainer right after a whole save (stop_after_save_small.sh), and the box runner of
cf-513ar resumes the run from that pair. results/<run>/elisa_part_record.txt: the start, the median rate of the log lines
of train.log, the data wait of data_wait.tsv, the retries and the chunk redraws of the stream, the stop, ema_tau and
rep_w, the pair on elisa and in S3 (md5 = S3 ETag). It copies the losses CSV (gzip), train.log, supervise.log,
stop_at.log, data_wait.tsv, net.tsv and the logs of w32k_small of the run to the results folder.
    python3 elisa_part_record_small.py <TAG> <k> [--out <elisa_part_record.txt>]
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

CF = Path("/home/jupyter/cf_runs/cf-513")
W = CF / "w32k_small"
E = CF / "runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/results"
RUNS = {"S64S": "timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k",
        "S128S": "timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=sorted(RUNS))
    p.add_argument("k", type=int)
    p.add_argument("--out")
    a = p.parse_args()
    run, k = RUNS[a.tag], a.k
    src, dst = CF / "elisa_train" / run, E / run
    (dst / "logs").mkdir(parents=True, exist_ok=True)
    for name in ("train.log", "supervise.log", "stop_at.log", "data_wait.tsv", "net.tsv"):
        shutil.copy2(src / "logs" / name, dst / "logs" / name)
    for name in (f"oom_guard_{a.tag}.log", f"s3_loop_{a.tag}.log", f"stop_after_save_{a.tag}.log",
                 f"pair_in_s3_{a.tag}_{k}k.txt"):
        if (W / "logs" / name).exists():
            shutil.copy2(W / "logs" / name, dst / "logs" / name)
    csv_path = src / "checkpoints" / f"{run}_losses.csv"
    with csv_path.open("rb") as f, gzip.open(dst / f"{run}_losses.csv.gz", "wb") as g:
        shutil.copyfileobj(f, g)
    rows = {int(r["step"]): r for r in csv.DictReader(csv_path.open())}
    last = max(rows)
    train = (src / "logs" / "train.log").read_text()
    rates = [float(m.group(1)) for m in re.finditer(r"^\[ *\d+\] .* ([0-9.]+) steps/s", train, re.M)]
    waits = [tuple(map(float, line.split())) for line in (src / "logs" / "data_wait.tsv").read_text().splitlines()
             if len(line.split()) == 4]
    wait = 100 * sum(w[2] for w in waits) / sum(w[3] for w in waits)
    tries = [int(t) for t in re.findall(r"failed, try (\d+)/20", train)]
    n429 = train.count("429 Client Error")
    redraws = subprocess.run([sys.executable, str(W / "redraws.py"), str(src / "logs" / "train.log")],
                             capture_output=True, text=True).stdout.strip()
    stop = [line[21:].replace(f"stop_after_save ({a.tag}): ", "")
            for line in (W / "logs" / f"stop_after_save_{a.tag}.log").read_text().splitlines()
            if "SIGTERM to the trainer" in line or "pair loads" in line]
    prefix = f"manual/cf_runs/cf-513/{run}/ckpt/"
    s3 = {key: (int(size), etag) for _, key, size, etag in
          (line.split("\t") for line in (src / "s3_record.tsv").read_text().splitlines() if line.strip())}
    pair = []
    for n in (f"{run}_{k}k.pth", f"{run}_{k}k_optimizer.pth"):
        f = src / "checkpoints" / n
        h, held = md5(f), s3.get(prefix + n)
        same = held is not None and held == (f.stat().st_size, h)
        pair.append(f"  {n}: md5 {h}, {f.stat().st_size:,} bytes; S3 s3://model.artifacts/{prefix}{n}: "
                    + ("the same bytes (ETag = md5)" if same else "NOT THE SAME BYTES OR NOT IN S3"))
    sup = (src / "logs" / "supervise.log").read_text().strip().splitlines()
    ema = ", ".join(f"{float(rows[s]['ema_tau']):.10f} at step {s:,}" for s in (1, k * 1000) if s in rows)
    text = (f"The elisa part of {run} ({a.tag}, cf#513): steps 1 to {k * 1000:,} on elisa GPU 0, then the box cf-513ar\n\n"
            "The order: the user (relayed by rnd#901, about 15:55 UTC, 2026-12-21): \"TImestral and contrastive go on their "
            "boxes, not here if you need compute.\" The orchestrator: stop the trainer right after its whole "
            f"{k}k save, release the booking of elisa GPU 0; the box runner of cf-513ar resumes the run from the {k}k pair.\n"
            f"The start: {sup[0][21:] if sup else 'no line'} (start_record.txt; code f2c21236). The median rate of the "
            f"{len(rates)} log lines of train.log: {statistics.median(rates):.2f} steps/s. The data wait over the run "
            f"(data_wait.tsv): {wait:.1f} % of the step time.\n"
            f"The stream: {len(tries)} range reads failed at least once ({n429} with 429 Too Many Requests), the highest try "
            f"{max(tries) if tries else 0} of 20. {redraws}\n"
            f"The stop (stop_after_save_small.sh, logs/stop_after_save_{a.tag}.log): {'; '.join(stop)}. The last step of "
            f"the losses CSV is {last:,}: the steps after {k * 1000:,} are in no save, and the box resumes from the {k}k "
            "pair.\n"
            f"The EMA ramp: ema_tau of the losses CSV is {ema}; rep_w {rows[last].get('rep_w')}. The loss is finite at "
            f"each step: {all(abs(float(r['loss'])) < float('inf') for r in rows.values())}.\n"
            f"The {k}k pair (the resume point of the box):\n" + "\n".join(pair) + "\n"
            "Here: logs/ (train.log, supervise.log, stop_at.log, data_wait.tsv, net.tsv and the logs of w32k_small of the "
            "run) and the losses CSV in gzip.\n")
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
