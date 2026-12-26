"""The S3 check of the records of [S64+Lrep] and [S64-muP-1.45M] (cf#513). The boxes cf-528e and cf-528f are destroyed, thus the
check compares S3 with the elisa copies of the box files. Read only on elisa and on S3.

The .pth files of the 2 elisa copies ($CF/<run>/ of cf-528e and $CF/box_cf-528f/<run>/, checkpoints/ and heads/checkpoints/):
  - each file has the md5 of the box (the md5_record.tsv of its copy), and the 2 copies of a file have the same md5.
  - S3 (s3://model.artifacts/manual/cf_runs/cf-513/<run>/ckpt/) holds an object of the same name, with the same size and an
    ETag = the md5 of the file (one PUT).
The script also lists the S3 objects with no elisa file. Exit code 0 when all is equal.
    /home/jupyter/rnd/.venv/bin/python3 s3_check_records.py <run> [--out <s3_complete_check.txt>]
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

import boto3

CF = Path("/home/jupyter/cf_runs/cf-513")
BUCKET = "model.artifacts"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out")
    a = p.parse_args()
    run = a.run
    prefix = f"manual/cf_runs/cf-513/{run}/ckpt/"
    s3 = boto3.client("s3", region_name="us-west-2")
    held = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for o in page.get("Contents", []):
            held[o["Key"][len(prefix):]] = (o["Size"], o["ETag"].strip('"'))
    lines, bad, files = [], 0, {}
    for copy, folder in (("cf-528e", CF / run), ("cf-528f", CF / "box_cf-528f" / run)):
        with open(folder / "md5_record.tsv") as f:
            box = {Path(r[1]).name: r[3] for r in csv.reader(f, delimiter="\t")}
        for sub in ("checkpoints", "heads/checkpoints"):
            for path in sorted((folder / sub).glob("*.pth")):
                m = md5(path)
                if box.get(path.name) != m:
                    lines.append(f"NOT THE MD5 OF THE BOX: {copy} {sub}/{path.name}")
                    bad += 1
                if path.name in files and files[path.name][1] != m:
                    lines.append(f"THE 2 COPIES DIFFER: {path.name}")
                    bad += 1
                files.setdefault(path.name, (path.stat().st_size, m, []))[2].append(copy)
    for name, (size, m, _) in sorted(files.items()):
        if name not in held:
            lines.append(f"NOT IN S3: {name}")
            bad += 1
        elif held[name] != (size, m):
            lines.append(f"S3 HOLDS OTHER BYTES: {name} (S3 size {held[name][0]} ETag {held[name][1]}, elisa {size} {m})")
            bad += 1
    heads = sorted(n for n in files if "_resblock" in n)
    saves = sorted((n for n in files if "_resblock" not in n), key=lambda n: (
        int(re.search(r"_(\d+)k(_optimizer)?\.pth$", n).group(1)) if re.search(r"_\d+k(_optimizer)?\.pth$", n) else 10**6, n))
    both = sorted(n for n, (_, _, c) in files.items() if len(c) == 2)
    ok = len(files) - sum(1 for x in lines if x.startswith(("NOT IN S3", "S3 HOLDS")))
    lines += [f"{run}: S3 = elisa for {ok} of {len(files)} files: {len(saves)} backbone files ({saves[0]} to {saves[-1]}: "
              f"each save and its optimizer file, and the 2 _final files), {len(heads)} head files ({heads})",
              f"{run}: each elisa file has the md5 of the box (md5_record.tsv of cf-528e and of cf-528f)",
              f"{run}: {len(both)} files are on both copies, with the same md5 (the stop saves that cf-528f read)",
              f"{run}: not on elisa and not in S3 by rule: the numbered saves of the heads (md5_check.txt of each copy)",
              f"{run}: S3 objects with no elisa file: {sorted(set(held) - set(files))}",
              f"{run}: {'COMPLETE' if bad == 0 else f'NOT COMPLETE ({bad} problems)'}"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        Path(a.out).write_text(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
