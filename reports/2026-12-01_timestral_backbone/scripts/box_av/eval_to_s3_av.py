"""cf#513, 2026-12-23 (the order of the orchestrator of about 09:55 UTC: each head final and score in S3 and on elisa before the end of
cf-513av): the score folders of the stops scored on cf-513av, from elisa ($CF/<run>/eval/<k>k/<label>_<sha8>/) to
s3://model.artifacts/manual/cf_runs/cf-513/<run>/eval/<k>k/<label>_<sha8>/. One PUT for each file, so the ETag is the md5 of the file:
the script checks it. A key that holds an object with the same md5 stays. A key with another md5 is not written (a line FAIL).
    python3 eval_to_s3_av.py <run>:<k>,<k> [...]
"""
import hashlib
import sys
from pathlib import Path

import boto3

CF = Path("/home/jupyter/cf_runs/cf-513")
s3 = boto3.client("s3", region_name="us-west-2")
bad = 0
for spec in sys.argv[1:]:
    run, ks = spec.split(":")
    n = same = 0
    for k in ks.split(","):
        for d in sorted((CF / run / "eval" / f"{k}k").glob("*_*")):
            res = d / "gift_eval_results" / "all_results.csv"   # the elisa copy has no end file: the 97 rows and the header
            if not res.is_file() or len(res.read_text().splitlines()) != 98:
                continue
            for f in sorted(p for p in d.rglob("*") if p.is_file()):
                key = f"manual/cf_runs/cf-513/{run}/eval/{f.relative_to(CF / run / 'eval')}"
                md5 = hashlib.md5(f.read_bytes()).hexdigest()
                try:
                    etag = s3.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
                except s3.exceptions.ClientError:
                    etag = None
                if etag is None:
                    s3.put_object(Bucket="model.artifacts", Key=key, Body=f.read_bytes())
                    etag = s3.head_object(Bucket="model.artifacts", Key=key)["ETag"].strip('"')
                    n += 1
                else:
                    same += 1
                if etag != md5:
                    print(f"FAIL {key}: ETag {etag}, md5 {md5}")
                    bad += 1
    print(f"{run} {ks}: {n} files written, {same} already in S3, ETag = md5 for each file" if not bad else f"{run}: FAIL")
sys.exit(1 if bad else 0)
