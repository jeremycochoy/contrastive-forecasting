"""cf#513, 2026-12-21 (run_box_au_small_brief.md, eval_to_s3_at.py of box_at with no change): the score folders of one stop from elisa to S3, after STOP COMPLETE. The brief: "Each
head final and each score folder on elisa ($CF/<run>/heads/, $CF/<run>/eval/<k>k/) and in S3." Each file of
$CF/<run>/eval/<k>k/<label>_<sha8>/ (score.log, tries, gift_eval_results/summary.txt, all_results.csv, context.txt) goes to
s3://model.artifacts/manual/cf_runs/cf-513/<run>/eval/<k>k/<label>_<sha8>/<the same path>, the layout of run C. One PUT for each file,
so the S3 ETag is the md5 of the file: the script checks it. A key that holds an object with that md5 stays. A key that holds an
object with another md5 stays too, and the script reports it (exit code 1).
    python3 eval_to_s3_at.py <run> <k> <sha8> [<label> ...]   (labels: ts ts_c8192 ts_c1024 by default)
"""
import hashlib
import sys
import time
from pathlib import Path

import boto3

CF = Path("/home/jupyter/cf_runs/cf-513")
BUCKET = "model.artifacts"


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} eval_to_s3: {message}", flush=True)


def main():
    run, k, sha = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    labels = sys.argv[4:] or ["ts", "ts_c8192", "ts_c1024"]
    client = boto3.client("s3", region_name="us-west-2")
    bad = sent = kept = 0
    for label in labels:
        folder = CF / run / "eval" / f"{k}k" / f"{label}_{sha}"
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        if not (folder / "gift_eval_results" / "summary.txt").is_file():
            log(f"{folder}: no summary.txt"); bad += 1
            continue
        for path in files:
            key = f"manual/cf_runs/cf-513/{run}/eval/{k}k/{label}_{sha}/{path.relative_to(folder)}"
            body = path.read_bytes()
            md5 = hashlib.md5(body).hexdigest()
            try:
                found = client.head_object(Bucket=BUCKET, Key=key)["ETag"].strip('"')
            except client.exceptions.ClientError:
                found = None
            if found == md5:
                kept += 1
                continue
            if found is not None:
                log(f"{key}: S3 holds another object (ETag {found}, the file md5 {md5}): kept, not written"); bad += 1
                continue
            etag = client.put_object(Bucket=BUCKET, Key=key, Body=body)["ETag"].strip('"')
            if etag != md5:
                log(f"{key}: the ETag {etag} is not the md5 {md5}"); bad += 1
                continue
            sent += 1
    log(f"{run} {k}k: {sent} files sent, {kept} files in S3 before, {bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
