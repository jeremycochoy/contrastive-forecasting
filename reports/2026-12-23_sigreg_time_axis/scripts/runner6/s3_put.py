"""cf#528 (run_brief_r1.md, "The copies and the records"): one file of elisa to S3, with the size and ETag check. One PUT
(put_object: no multipart), thus the ETag of the object is the md5 of the file. Then head_object: the size and the ETag of
the object must equal the size and the md5 of the elisa file. It prints one record line (UTC time, key, size, ETag).
Exit code 0: the check passes. An object that exists with the same size and ETag is not sent again.
    python3 s3_put.py <file> <key>      (the bucket model.artifacts)
"""
import hashlib
import os
import sys
import time

import boto3

BUCKET = "model.artifacts"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main(path, key):
    s3 = boto3.client("s3", region_name="us-west-2")
    size, digest = os.path.getsize(path), md5(path)
    try:
        h = s3.head_object(Bucket=BUCKET, Key=key)
        if h["ContentLength"] == size and h["ETag"].strip('"') == digest:
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{key}\t{size}\t{digest}\talready in S3")
            return 0
    except s3.exceptions.ClientError:
        pass
    with open(path, "rb") as f:
        s3.put_object(Bucket=BUCKET, Key=key, Body=f)
    h = s3.head_object(Bucket=BUCKET, Key=key)
    etag = h["ETag"].strip('"')
    ok = h["ContentLength"] == size and etag == digest
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{key}\t{h['ContentLength']}\t{etag}\t"
          f"{'size and ETag = elisa' if ok else f'MISMATCH: elisa size {size}, md5 {digest}'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
