"""cf#513, 2026-12-21 (runner 2): check that S3 holds the 2 files of one save of an elisa run folder with the bytes of
elisa (S3 ETag = the md5 of the elisa file: s3_local_copy.py sends each file in one PUT). It prints, for each file, the
elisa path, the md5, the size and the S3 URI. Exit code 0 when both files match.
    /home/jupyter/rnd/.venv/bin/python3 pair_in_s3.py <run folder> <k>
"""
import hashlib
import os
import sys

import boto3

BUCKET, REGION = "model.artifacts", "us-west-2"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    folder, k = sys.argv[1].rstrip("/"), int(sys.argv[2])
    run = os.path.basename(folder)
    s3 = boto3.client("s3", region_name=REGION)
    bad = 0
    for n in (f"{run}_{k}k.pth", f"{run}_{k}k_optimizer.pth"):
        path, key = os.path.join(folder, "checkpoints", n), f"manual/cf_runs/cf-513/{run}/ckpt/{n}"
        h, size = md5(path), os.path.getsize(path)
        try:
            o = s3.head_object(Bucket=BUCKET, Key=key)
            same = o["ETag"].strip('"') == h and o["ContentLength"] == size
        except Exception as e:  # not in S3
            same, o = False, {"error": str(e)[:80]}
        bad += not same
        print(f"{n}: md5 {h}, {size} bytes, elisa {path}, S3 s3://{BUCKET}/{key}: "
              f"{'same bytes (ETag = md5)' if same else 'NOT THE SAME: ' + str(o.get('error', o.get('ETag')))}")
    print("PAIR IN S3" if not bad else "PAIR NOT IN S3")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
