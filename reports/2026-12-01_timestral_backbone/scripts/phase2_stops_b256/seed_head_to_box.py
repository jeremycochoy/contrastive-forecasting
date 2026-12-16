#!/usr/bin/env python3
"""cf#513, 2026-12-16: put the head final of one save of a run from S3 in heads/checkpoints/ of the run folder of a box,
for its scores (run_phase2_stops_brief.md: the heads train on cf-513aj, the scores run on cf-513v). The file goes
through <name>.part and its ETag check (s3_box_copy.get_to_box), then gets its S3 name. Exit 0: the file is on the box.
  python3 seed_head_to_box.py <run> <root@ip> <port> <save name, no .pth> [--box-h /workspace/cf513]
"""
import argparse
import shlex
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} seed_head: {message}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("box", help="the ssh target, root@<ip>")
    p.add_argument("port")
    p.add_argument("save", help="the name of the backbone save, with no .pth")
    p.add_argument("--box-h", default="/workspace/cf513", help="the folder of the runs on the box")
    a = p.parse_args()
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(a.box, a.port)
    name = f"{a.save}_resblock_final.pth"
    key = f"manual/cf_runs/cf-513/{a.run}/heads/{name}"
    held = S.head(client, key)
    if held is None:
        raise SystemExit(f"no object {key}")
    folder = f"{a.box_h}/{a.run}/heads/checkpoints"
    path = f"{folder}/{name}"
    box.run(f"mkdir -p {shlex.quote(folder)}")
    if box.run(f"[ -s {shlex.quote(path)} ]").returncode == 0 and S.same_on_box(box, path, held):
        log(f"{name}: on the box before, ETag = the S3 object")
        return
    S.get_to_box(box, client, key, path, held)
    log(f"{name}: on the box in {folder}, ETag {held[1]} = the S3 object")


if __name__ == "__main__":
    main()
