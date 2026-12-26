"""cf#528 run 2 (run_brief_r2.md, "Money and the box": each save on S3, with the sizes and the md5 against the box): for each
row of md5_record.tsv of pull.sh (UTC time, the file, the size and the md5 of the box), head_object of
s3://model.artifacts/<prefix>/<name>: the size and the ETag (one PUT: the md5) must equal those of the box. It also checks
that each .pth file of the elisa run folder has a row. Exit code 0: each file is ok.
    python3 audit_s3.py <elisa run folder> <S3 prefix>
"""
import csv
import os
import sys

import boto3

BUCKET = "model.artifacts"


def main(folder, prefix):
    s3 = boto3.client("s3", region_name="us-west-2")
    with open(os.path.join(folder, "md5_record.tsv")) as f:
        rows = {r[1]: (int(r[2]), r[3]) for r in csv.reader(f, delimiter="\t")}
    on_elisa = sorted(os.path.relpath(os.path.join(d, n), folder) for d, _, ns in os.walk(folder) for n in ns
                      if n.endswith(".pth"))
    bad = 0
    for path in on_elisa:
        if path not in rows:
            print(f"NO ROW {path}")
            bad += 1
    for path, (size, md5) in sorted(rows.items()):
        key = f"{prefix}/{os.path.basename(path)}"
        try:
            h = s3.head_object(Bucket=BUCKET, Key=key)
            s, e = h["ContentLength"], h["ETag"].strip('"')
        except s3.exceptions.ClientError as err:
            s, e = None, f"head_object: {err}"
        ok = s == size and e == md5
        bad += not ok
        print(f"{'ok' if ok else 'MISMATCH'} {path}: box size {size} md5 {md5}; S3 size {s} ETag {e}")
    print(f"{len(rows)} files of md5_record.tsv, {len(on_elisa)} .pth files on elisa, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2].rstrip("/")))
