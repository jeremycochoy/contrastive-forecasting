#!/usr/bin/env python3
"""cf#513, 2026-12-16: copy the eval folders of one stop from elisa to S3 (the order of the orchestrator of about 13:24 UTC:
"copy the head final and the 2 eval folders to elisa and S3"). Each file of $CF/<run>/eval/<k>k/ goes to
s3://model.artifacts/manual/cf_runs/cf-513/<run>/eval/<k>k/<the same path> (one PUT, so the ETag is the md5 of the file:
checked), unless S3 holds an object at that key.
    python3 eval_to_s3.py <run> <k>
"""
import hashlib
import os
import sys
import time

import boto3

CF = "/home/jupyter/cf_runs/cf-513"


def main():
    run, k = sys.argv[1], sys.argv[2]
    client = boto3.client("s3", region_name="us-west-2")
    root = f"{CF}/{run}/eval/{k}k"
    n = 0
    for folder, _, files in os.walk(root):
        for name in sorted(files):
            path = os.path.join(folder, name)
            key = f"manual/cf_runs/cf-513/{run}/eval/{k}k/{os.path.relpath(path, root)}"
            md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
            try:
                held = client.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
            except client.exceptions.ClientError:
                held = None
            if held is None:
                client.upload_file(path, "model.artifacts", key)
                held = client.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
            ok = held == md5
            n += ok
            print(f"{time.strftime('%FT%TZ', time.gmtime())} {run} {k}k: {os.path.relpath(path, root)}: "
                  f"{'in S3, ETag = md5' if ok else 'S3 HOLDS OTHER BYTES'}", flush=True)
    print(f"{run} {k}k: {n} files in S3 with the md5 of elisa")


if __name__ == "__main__":
    main()
