#!/usr/bin/env python3
"""cf#513, 2026-12-16: the code snapshot code_<sha8> from cf-513aj (its tree has the md5 of elisa) to another box through S3,
when the elisa uplink is slow. On the source box: a tar of /workspace/cf513/code_<sha8>, one PUT to S3 with a presigned URL
(on the input of curl, never on a command line), the ETag = the md5 of the tar on the box. On the target box: the tar in N
parallel range reads (a python program on the input of ssh), the md5 = the ETag, the extract into code_<sha8>.part, the md5
of the tree against elisa, the final name at MATCH. Then the S3 object and the 2 tars are deleted.
  python3 code_from_aj.py <sha8> <source root@ip> <source port> <target root@ip> <target port> [N=32]
"""
import subprocess
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/scratch_b256")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402
from code_s3_parallel import GET, SUMS  # noqa: E402


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} code_from_aj: {message}", flush=True)


def main():
    sha8, src, srcp, dst, dstp = sys.argv[1:6]
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 32
    key = f"manual/cf_runs/cf-513/tmp/code_{sha8}_from_aj.tar"
    code, dest, tar = f"/workspace/cf513/code_{sha8}", f"/workspace/cf513/code_{sha8}", f"/workspace/code_{sha8}_send.tar"
    a, b = S.Box(src, srcp), S.Box(dst, dstp)
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    if b.run(f"[ ! -e {dest} ] && rm -rf {dest}.part && mkdir -p {dest}.part").returncode:
        raise SystemExit(f"FAIL: {dest} exists on the target, or no ssh")
    out = a.run(f"tar -C {code} --exclude=.git --exclude=__pycache__ -cf {tar} . && md5sum {tar} | cut -c1-32 && stat -c %s {tar}")
    md5, size = out.stdout.split()[:2]
    start = time.time()
    code_, err = S.curl_on_box(a, f"-T {tar}", S.put_url(client, key))
    held = S.head(client, key)
    if code_ or held is None or held[1] != md5:
        raise SystemExit(f"FAIL: the PUT from the source: curl {code_} {err}, S3 {held}, md5 {md5}")
    log(f"the tar ({int(size) / 1e6:.0f} MB) from the source box to S3 in {time.time() - start:.0f} s, ETag = md5 {md5}")
    start = time.time()
    path = f"/workspace/code_{sha8}_recv.tar"
    out = b.run("python3 -", stdin=GET.format(url=S.get_url(client, key), size=held[0], path=path, n=n))
    got = b.run(f"md5sum {path}").stdout[:32]
    if out.returncode or got != md5:
        raise SystemExit(f"FAIL: the tar on the target: exit code {out.returncode}, md5 {got}, want {md5}")
    log(f"the tar on the target box in {time.time() - start:.0f} s ({n} ranges), md5 {got} = the S3 ETag")
    out = b.run(f"tar -C {dest}.part -xf {path} && rm -f {path}")
    if out.returncode:
        raise SystemExit(f"FAIL: the extract on the target: {out.stderr[-300:]}")
    want = subprocess.run(["bash", "-c", SUMS], cwd=f"/home/jupyter/cf_runs/cf-513/code_{sha8}", capture_output=True, text=True).stdout.strip()
    tree = b.run(f"cd {dest}.part && {SUMS}").stdout.strip()
    client.delete_object(Bucket=S.BUCKET, Key=key)
    a.run(f"rm -f {tar}")
    if not want or want != tree:
        raise SystemExit(f"FAIL: md5 of the tree: elisa {want} target {tree} MISMATCH")
    if b.run(f"mv {dest}.part {dest}").returncode:
        raise SystemExit(f"FAIL: the move to {dest}")
    log(f"md5 of the tree: elisa {want} box {tree} MATCH")


if __name__ == "__main__":
    main()
