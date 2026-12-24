"""Copy a code folder of cf#513 from one box to another through S3, with no byte through the uplink of
elisa (round 3: the elisa uplink gave 8 kB/s to 0.9 MB/s to the Taiwan box, for a tree of 410 MB).

1. The source box makes a tar of <box h>/<code> and sends it with a presigned PUT (curl reads the URL on
   its input, as in s3_box_copy.py). S3 must hold the md5 of the tar as its ETag.
2. The target box downloads it with a presigned GET and checks its md5.
3. The target box unpacks it to <box h>/<code>. tar keeps the mtimes, so the rsync of setup_box.sh then
   sends no file. It refuses a target box that holds <box h>/<code>.
4. The tar leaves both boxes and S3.
setup_box.sh stays the gate: it compares the md5 of the tree on the box with the md5 of elisa.
    python3 relay_code.py <code folder> <from box> <from port> <to box> <to port>
"""
import argparse
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3_box_copy as S  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    for name in ("code", "src", "src_port", "dst", "dst_port"):
        p.add_argument(name)
    p.add_argument("--box-h", default="/workspace/cf513")
    p.add_argument("--card", default="cf-513")
    a = p.parse_args()
    import boto3
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    src, dst = S.Box(a.src, a.src_port), S.Box(a.dst, a.dst_port)
    q = shlex.quote
    folder, tar = f"{a.box_h}/{a.code}", f"/workspace/relay_{a.code}.tar"
    key = f"manual/cf_runs/{a.card}/relay/{a.code}.tar"
    if dst.run(f"ls -d {q(folder)}").returncode == 0:
        raise SystemExit(f"the target box holds {folder}")
    r = src.run(f"set -e; cd {q(a.box_h)}; tar -cf {q(tar)} {q(a.code)}; md5sum {q(tar)} | cut -c1-32; "
                f"stat -c %s {q(tar)}; find {q(a.code)} -type f | wc -l")
    if r.returncode:
        raise SystemExit(f"tar on the source box failed: {r.stderr.strip()[:300]}")
    md5, size, files = r.stdout.split()
    print(f"source: {tar}, {int(size):,} bytes, {files} files, md5 {md5}", flush=True)
    try:
        code, error = S.curl_on_box(src, f"-T {q(tar)}", S.put_url(client, key))
        if code:
            raise SystemExit(f"PUT: curl exit code {code}: {error}")
        held = S.head(client, key)
        if held != (int(size), md5):
            raise SystemExit(f"S3 holds {held}, not the tar of the source box")
        print(f"S3: {key}, ETag {md5} = the tar of the source box", flush=True)
        dst.run(f"mkdir -p {q(a.box_h)}")
        code, error = S.curl_on_box(dst, f"-o {q(tar)}", S.get_url(client, key))
        if code:
            raise SystemExit(f"GET: curl exit code {code}: {error}")
        got = dst.run(f"md5sum {q(tar)} | cut -c1-32").stdout.strip()
        if got != md5:
            raise SystemExit(f"the tar on the target box has the md5 {got}, not {md5}")
        r = dst.run(f"set -e; cd {q(a.box_h)}; tar -xf {q(tar)}; find {q(a.code)} -type f | wc -l")
        if r.returncode or r.stdout.strip() != files:
            raise SystemExit(f"unpack on the target box: exit code {r.returncode}, {r.stdout.strip()} files "
                             f"({files} in the tar) {r.stderr.strip()[:200]}")
        print(f"target: {folder}, {files} files, the tar md5 = the source", flush=True)
    finally:
        src.run(f"rm -f {q(tar)}")
        dst.run(f"rm -f {q(tar)}")
        client.delete_object(Bucket=S.BUCKET, Key=key)
        print(f"the tar left both boxes and S3 ({key})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
