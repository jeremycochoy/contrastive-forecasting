#!/usr/bin/env python3
"""cf#513, 2026-12-16: the end of copy_code_s3.py when the link of the box is full (the copy of GiftEvalPretrain): the
tar from S3 in N parallel range reads on the box (a python program on the input of ssh: the presigned URL never goes on
a command line or in a log), the ETag check, the extract into code_<sha8>.part, the md5 of the tree on both sides, the
final name at MATCH; then the S3 object and the elisa tar are deleted.
  python3 code_s3_parallel.py <sha8> <root@ip> <port> [N=32]
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402

SUMS = ('find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z '
        '| xargs -0 md5sum | md5sum | cut -c1-32')
GET = """
import concurrent.futures, urllib.request
url, size, path, n = {url!r}, {size}, {path!r}, {n}
step = (size + n - 1) // n
with open(path, "wb") as f:
    f.truncate(size)
def get(i):
    a, b = i * step, min(size, (i + 1) * step) - 1
    if a > b:
        return 0
    for t in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers={{"Range": f"bytes={{a}}-{{b}}"}}), timeout=900).read()
            if len(data) == b - a + 1:
                with open(path, "r+b") as f:
                    f.seek(a); f.write(data)
                return len(data)
        except Exception:
            pass
    raise SystemExit("a range failed 5 times")
with concurrent.futures.ThreadPoolExecutor(n) as pool:
    print(sum(pool.map(get, range(n))))
"""


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} code_s3_parallel: {message}", flush=True)


def main():
    sha8, target, port = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    src = f"/home/jupyter/cf_runs/cf-513/code_{sha8}"
    tar = f"/tmp/code_{sha8}_cf513.tar"
    key = f"manual/cf_runs/cf-513/tmp/code_{sha8}.tar"
    dest = f"/workspace/cf513/code_{sha8}"
    box = S.Box(target, port)
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    held = S.head(client, key)
    if held is None:
        raise SystemExit(f"FAIL: no object {key}")
    if box.run(f"[ ! -e {dest} ] && rm -rf {dest}.part && mkdir -p {dest}.part").returncode:
        raise SystemExit(f"FAIL: {dest} exists on the box, or no ssh")
    start = time.time()
    path = f"/workspace/code_{sha8}.tar"
    if box.run(f"[ -s {path} ]").returncode:   # a tar of an earlier try stays (09:50 UTC)
        out = box.run("python3 -", stdin=GET.format(url=S.get_url(client, key), size=held[0], path=path, n=n))
        if out.returncode:
            raise SystemExit(f"FAIL: the download on the box: exit code {out.returncode}")
    # The ETag check of s3_box_copy reads zip files only (a .pth): a tar gets the md5 of the elisa tar.
    want = subprocess.run(["md5sum", tar], capture_output=True, text=True).stdout[:32]
    got = box.run(f"md5sum {path}").stdout[:32]
    if not want or want != got:
        raise SystemExit(f"FAIL: the tar on the box: md5 {got}, elisa {want}")
    log(f"the tar on the box in {time.time() - start:.0f} s ({n} ranges), md5 {got} = the elisa tar (S3 ETag {held[1]})")
    out = box.run(f"tar -C {dest}.part -xf {path} && rm -f {path}")
    if out.returncode:
        raise SystemExit(f"FAIL: the extract on the box: {out.stderr[-300:]}")
    a = subprocess.run(["bash", "-c", SUMS], cwd=src, capture_output=True, text=True).stdout.strip()
    b = box.run(f"cd {dest}.part && {SUMS}").stdout.strip()
    if not a or a != b:
        raise SystemExit(f"FAIL: md5 of the tree: elisa {a} box {b} MISMATCH")
    if box.run(f"mv {dest}.part {dest}").returncode:
        raise SystemExit(f"FAIL: the move to {dest}")
    client.delete_object(Bucket=S.BUCKET, Key=key)
    os.remove(tar)
    log(f"md5 of the tree: elisa {a} box {b} MATCH")


if __name__ == "__main__":
    main()
