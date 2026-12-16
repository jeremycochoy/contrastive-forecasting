#!/usr/bin/env python3
"""cf#513, 2026-12-16: copy the head saves of a box to S3 before its destroy (the order of the orchestrator of about 13:08
UTC: "keep its head saves in S3 if one is written"). For each run of the list: each .pth file of heads/checkpoints/ on
the box (the numbered head saves, their optimizer files, and a final when it exists) goes to
s3://model.artifacts/manual/cf_runs/cf-513/<run>/heads/<name> (s3_box_copy.copy_file: never to a key that holds an
object, the ETag checked against the box file), and into the S3 record of the run.
    python3 head_saves_to_s3.py <root@ip> <port> <run> [<run> ...]
"""
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402


def main():
    target, port, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(target, port)
    for run in runs:
        def log(message):
            print(f"{time.strftime('%FT%TZ', time.gmtime())} {run}: {message}", flush=True)
        folder = f"/workspace/cf513/{run}/heads/checkpoints"
        names = sorted(n for n in box.run(f"ls {folder}").stdout.split() if n.endswith(".pth"))
        log(f"{len(names)} head .pth files on the box: {names}")
        for n in names:
            key = f"manual/cf_runs/cf-513/{run}/heads/{n}"
            if S.copy_file(box, client, key, f"{folder}/{n}", log):
                with open(f"/home/jupyter/cf_runs/cf-513/{run}/s3_box_record.tsv", "a") as f:
                    f.write(f"{time.strftime('%F %T', time.gmtime())}\t{key}\n")


if __name__ == "__main__":
    main()
