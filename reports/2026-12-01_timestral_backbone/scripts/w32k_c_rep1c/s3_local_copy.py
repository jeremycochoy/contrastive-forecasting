"""cf#513, 2026-12-20: the S3 copies of the elisa run of run_w32k_c_rep1c_elisa_brief.md (s3_box_copy.py of tools_sigrege01,
for a run folder on elisa: elisa sends the bytes). One pass:
  - each whole numbered save of checkpoints/ (a backbone and its optimizer file, both whole zip files, the optimizer file
    older than 30 s): the backbone goes to s3://model.artifacts/manual/cf_runs/cf-513/<run>/ckpt/.
  - the optimizer file of each stop (it stays), and of the newest whole save. Then the older optimizer files of other saves
    leave S3.
  - the _final pair and each EMERGENCY save, when they exist.
  - each head final of heads/checkpoints/ to .../<run>/heads/.
A file goes up in one PUT. Its S3 ETag must equal the MD5 of the elisa file, else the pass ends with exit code 1.
<record> (tsv) names each object: time, key, size, etag.
    python3 s3_local_copy.py <run folder> <record tsv> [--stops "10 20 40 60 80"]
"""
import argparse
import hashlib
import os
import re
import sys
import time
import zipfile

import boto3
from botocore.config import Config

BUCKET, REGION, CARD = "model.artifacts", "us-west-2", "cf-513"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def whole(path, min_age=30):
    try:
        if time.time() - os.path.getmtime(path) < min_age:
            return False
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("record")
    p.add_argument("--stops", default="10 20 40 60 80")
    a = p.parse_args()
    run = open(os.path.join(a.folder, "run.env")).read().split("\nRUN=", 1)[1].split("\n", 1)[0].strip()
    stops = {int(s) for s in a.stops.split()}
    ck, hd = os.path.join(a.folder, "checkpoints"), os.path.join(a.folder, "heads", "checkpoints")
    s3 = boto3.client("s3", region_name=REGION, config=Config(retries={"max_attempts": 10}))
    prefix = f"manual/cf_runs/{CARD}/{run}"
    held = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix + "/"):
        for o in page.get("Contents", []):
            held[o["Key"]] = (o["Size"], o["ETag"].strip('"'))
    names = set(os.listdir(ck)) if os.path.isdir(ck) else set()
    pat = re.compile(re.escape(run) + r"(?:_r(\d+))?_(\d+)k\.pth")
    saves = {}
    for n in names:
        m = pat.fullmatch(n)
        if m and n[:-4] + "_optimizer.pth" in names and whole(os.path.join(ck, n)) \
                and whole(os.path.join(ck, n[:-4] + "_optimizer.pth")):
            saves[(int(m.group(2)), int(m.group(1) or 1))] = n
    newest = max(saves) if saves else None
    todo = []  # (local path, key)
    for (k, r), n in sorted(saves.items()):
        todo.append((os.path.join(ck, n), f"{prefix}/ckpt/{n}"))
    for (k, r), n in sorted(saves.items()):
        if k in stops or (k, r) == newest:
            o = n[:-4] + "_optimizer.pth"
            todo.append((os.path.join(ck, o), f"{prefix}/ckpt/{o}"))
    for n in sorted(names):
        if (re.fullmatch(re.escape(run) + r"(?:_r\d+)?_final(?:_optimizer)?\.pth", n) or "EMERGENCY" in n) \
                and n.endswith(".pth") and whole(os.path.join(ck, n)):
            todo.append((os.path.join(ck, n), f"{prefix}/ckpt/{n}"))
    if os.path.isdir(hd):
        for n in sorted(os.listdir(hd)):
            if n.endswith("_final.pth") and "_optimizer" not in n and whole(os.path.join(hd, n)):
                todo.append((os.path.join(hd, n), f"{prefix}/heads/{n}"))
    bad, sent = 0, 0
    for path, key in todo:
        size, h = os.path.getsize(path), md5(path)
        if held.get(key) == (size, h):
            continue
        with open(path, "rb") as f:
            s3.put_object(Bucket=BUCKET, Key=key, Body=f)
        got = s3.head_object(Bucket=BUCKET, Key=key)
        etag = got["ETag"].strip('"')
        if got["ContentLength"] != size or etag != h:
            print(f"FAILED: {key}: S3 {got['ContentLength']} {etag}, elisa {size} {h}", flush=True)
            bad += 1
            continue
        held[key] = (size, h)
        sent += 1
        with open(a.record, "a") as rec:
            rec.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{key}\t{size}\t{etag}\n")
        print(f"sent {key} ({size} bytes, ETag = MD5 {etag})", flush=True)
    # the optimizer files of the saves that are neither a stop nor the newest leave S3, once the newest pair is in S3
    if newest is not None and not bad:
        keep = {saves[newest][:-4] + "_optimizer.pth"} | {n[:-4] + "_optimizer.pth" for (k, _), n in saves.items() if k in stops}
        new_opt = f"{prefix}/ckpt/{saves[newest][:-4]}_optimizer.pth"
        if new_opt in held:
            for key in sorted(held):
                n = key.rsplit("/", 1)[1]
                m = re.fullmatch(re.escape(run) + r"(?:_r(\d+))?_(\d+)k_optimizer\.pth", n)
                if key.startswith(prefix + "/ckpt/") and m and n not in keep:
                    s3.delete_object(Bucket=BUCKET, Key=key)
                    del held[key]
                    print(f"deleted {key} (not a stop, not the newest save)", flush=True)
    print(f"pass: {sent} sent, {bad} failed, {len(saves)} whole saves on elisa, newest {saves[newest] if newest else None}, "
          f"{sum(k.startswith(prefix + '/ckpt/') for k in held)} ckpt objects in S3", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
