"""cf#513, 2026-12-22: logs_to_s3_as.py of box_as for cf-513av ([F] and [F+Lrep], run_box_av_f_brief.md): only the box and the port change. The text of
logs_to_s3_as.py: logs_to_s3_ar.py of box_ar (the box and the folder logs/ for both runs. Each run trains on this box only.). The text of logs_to_s3_ar.py: logs_to_s3_aq.py of
w32k_fb32 for cf-513ar (blue and orange, run_box_ar_brief.md). The text of
logs_to_s3_aq.py: logs_to_s3_ap.py for cf-513aq (the fb32 run). Changes for cf-513ar: each losses CSV of the run on the box
(<run>_losses.csv, and <run>_r<n>_losses.csv of a resume), and the folder logs_cf-513ar/ in place of logs/ for [C] + L_rep
(its elisa logs, to the 25k save, go to logs/ with end_s3_rep1c.py of runner 2: the same names, thus another folder). The text of logs_to_s3_ap.py: logs_to_s3.py for cf-513ap (R32). The losses CSV and the logs of the trainer of a run to S3, as the 8k EMA-ramp runs have them
(s3://model.artifacts/manual/cf_runs/cf-513/<run>/logs/): <run>_losses.csv, train.log, supervise.log and stop_at.log. The box
sends each file in one PUT (a presigned URL on the input of curl, never on a command line or in a log), so the S3 ETag is the
md5 of the file: the script checks it against the md5 of the box file. A key that holds an object with that md5 stays.
    python3 logs_to_s3_2_av.py <cf-513av|cf-513bb|cf-513bc|cf-513bd|cf-513be> <run> [<run> ...]
logs_to_s3_2_av.py (2026-12-22): the box from the first argument, and supervise_r1.log (the first part of a resumed run) when it exists.
2026-12-23: LOGS_FOLDER=<folder> in the environment (default logs): the logs of one box of a run that moved (logs_cf-513bi, ...).
"""
import os
import re
import shlex
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402

BOXES = {"cf-513av": ("root@70.78.140.110", "37502"), "cf-513bb": ("root@70.69.196.44", "35977"),
         "cf-513bc": ("root@31.13.216.156", "41568"), "cf-513bd": ("root@66.109.25.92", "61153"),
         "cf-513be": ("root@204.244.133.155", "33917"), "cf-513bi": ("root@174.78.228.101", "41004"),
         "cf-513bh": ("root@70.69.196.44", "17065"), "cf-513bg": ("root@72.19.63.172", "50255")}
H = "/workspace/cf513"


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {message}", flush=True)


def main():
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(*BOXES[sys.argv[1]])
    bad = 0
    for run in sys.argv[2:]:
        folder = os.environ.get("LOGS_FOLDER", "logs")   # 2026-12-23: a run on several boxes: one folder for each box
        names = box.run(f"ls {shlex.quote(f'{H}/{run}/checkpoints')}").stdout.split()
        csvs = [f"{H}/{run}/checkpoints/{n}" for n in sorted(names)
                if re.fullmatch(re.escape(run) + r"(?:_r\d+)?_losses\.csv", n)]
        logs = box.run(f"ls {shlex.quote(f'{H}/{run}/logs')}").stdout.split()
        extra = [f"{H}/{run}/logs/supervise_r1.log"] if "supervise_r1.log" in logs else []   # the first part of a resumed run
        for path in csvs + [f"{H}/{run}/logs/train.log", f"{H}/{run}/logs/supervise.log", f"{H}/{run}/logs/stop_at.log"] + extra:
            key = f"manual/cf_runs/cf-513/{run}/{folder}/{path.rsplit('/', 1)[1]}"
            out = box.run(f"md5sum {shlex.quote(path)}").stdout.split()
            if not out:
                log(f"{key}: NO FILE on the box")
                bad += 1
                continue
            md5 = out[0]
            held = S.head(client, key)
            if held is not None and held[1] == md5:
                log(f"{key}: in S3 before, ETag = md5 {md5}")
                continue
            if held is not None:
                log(f"{key}: S3 holds another object (ETag {held[1]}, md5 of the box {md5}): not written")
                bad += 1
                continue
            code, error = S.curl_on_box(box, f"-T {shlex.quote(path)}", S.put_url(client, key))
            held = S.head(client, key)
            ok = code == 0 and held is not None and held[1] == md5
            bad += not ok
            log(f"{key}: {'ETag = md5' if ok else 'FAIL'} {md5} ({held[0] if held else 0} bytes; curl exit code {code} {error})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
