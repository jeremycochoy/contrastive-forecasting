"""cf#513, 2026-12-18: the logs of the first part of run C (cf-513an, steps 1 to 50,200; the box failed) from their elisa copies to
S3 under <run>/logs/cf-513an/: the losses CSV, train.log, supervise.log and stop_at.log. One PUT each, so the ETag is the md5 of the
file: checked. A key that holds an object with that md5 stays.
    python3 logs_to_s3_elisa.py <run>
"""
import hashlib
import sys
import time

import boto3

CF = "/home/jupyter/cf_runs/cf-513"
run = sys.argv[1]
client = boto3.client("s3", region_name="us-west-2")
bad = 0
for path in (f"{CF}/{run}/checkpoints/{run}_losses.csv", f"{CF}/{run}/logs_box_cf-513an/train.log",
             f"{CF}/{run}/logs_box_cf-513an/supervise.log", f"{CF}/{run}/logs_box_cf-513an/stop_at.log"):
    key = f"manual/cf_runs/cf-513/{run}/logs/cf-513an/{path.rsplit('/', 1)[1]}"
    data = open(path, "rb").read()
    md5 = hashlib.md5(data).hexdigest()
    try:
        held = client.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
    except client.exceptions.ClientError:
        held = None
    if held is None:
        client.put_object(Bucket="model.artifacts", Key=key, Body=data)
        held = client.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
    ok = held == md5
    bad += not ok
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {key}: {'ETag = md5' if ok else 'FAIL'} {md5} ({len(data)} bytes)", flush=True)
sys.exit(1 if bad else 0)
