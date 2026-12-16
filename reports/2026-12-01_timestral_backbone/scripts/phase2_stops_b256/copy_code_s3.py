#!/usr/bin/env python3
"""cf#513, 2026-12-16: copy a code snapshot of elisa ($CF/code_<sha8>, no .git, no __pycache__) to a box through S3, when
the ssh link from elisa to the box is slow (cf-513aj: about 70 KB/s, S3 about 1.3 MB/s). In order: a tar of the folder
on elisa; the tar to s3://model.artifacts/manual/cf_runs/cf-513/tmp/; on the box: curl of a presigned GET (the URL goes
on the input of curl, never on a command line or in a log), the ETag check, the extract into code_<sha8>.part; the md5
of the tree on both sides; at MATCH the folder gets its final name; the S3 object and the 2 tars are deleted.
The log line "MATCH" is the check of the setup scripts.
  python3 copy_code_s3.py <sha8> <root@ip> <port>
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
from boto3.s3.transfer import TransferConfig  # noqa: E402
import s3_box_copy as S  # noqa: E402

SUMS = ('find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z '
        '| xargs -0 md5sum | md5sum | cut -c1-32')


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} copy_code_s3: {message}", flush=True)


def main():
    sha8, target, port = sys.argv[1:4]
    src = f"/home/jupyter/cf_runs/cf-513/code_{sha8}"
    tar = f"/tmp/code_{sha8}_cf513.tar"
    key = f"manual/cf_runs/cf-513/tmp/code_{sha8}.tar"
    dest = f"/workspace/cf513/code_{sha8}"
    box = S.Box(target, port)
    if box.run(f"[ ! -e {dest} ] && rm -rf {dest}.part /workspace/code_{sha8}.tar && mkdir -p {dest}.part").returncode:
        raise SystemExit(f"FAIL: {dest} exists on the box, or no ssh")
    subprocess.run(["tar", "-C", src, "--exclude=.git", "--exclude=__pycache__", "-cf", tar, "."], check=True)
    size = os.path.getsize(tar)
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    start = time.time()
    client.upload_file(tar, S.BUCKET, key, Config=TransferConfig(multipart_chunksize=16 << 20, max_concurrency=16))
    took = time.time() - start
    held = S.head(client, key)
    log(f"the tar ({size / 1e6:.0f} MB) in S3 in {took:.0f} s ({size / 1e6 / took:.2f} MB/s)")
    start = time.time()
    S.get_to_box(box, client, key, f"/workspace/code_{sha8}.tar", held)
    log(f"the tar on the box in {time.time() - start:.0f} s, ETag {held[1]} = the S3 object")
    out = box.run(f"tar -C {dest}.part -xf /workspace/code_{sha8}.tar && rm -f /workspace/code_{sha8}.tar")
    if out.returncode:
        raise SystemExit(f"FAIL: the extract on the box: {out.stderr[-300:]}")
    a = subprocess.run(["bash", "-c", SUMS], cwd=src, capture_output=True, text=True).stdout.strip()
    b = box.run(f"cd {dest}.part && {SUMS}").stdout.strip()
    client.delete_object(Bucket=S.BUCKET, Key=key)
    os.remove(tar)
    if not a or a != b:
        raise SystemExit(f"FAIL: md5 of the tree: elisa {a} box {b} MISMATCH")
    if box.run(f"mv {dest}.part {dest}").returncode:
        raise SystemExit(f"FAIL: the move to {dest}")
    log(f"md5 of the tree: elisa {a} box {b} MATCH")


if __name__ == "__main__":
    main()
