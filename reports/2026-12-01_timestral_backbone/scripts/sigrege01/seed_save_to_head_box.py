#!/usr/bin/env python3
"""cf#513, 2026-12-15: put the pair of one save of a run from S3 in the save folder of a head box that holds other saves.

s3_box_copy.seed refuses a folder with a .pth file. This script uses its pair_to_box: the backbone first, then the
optimizer file, each through <name>.part and its ETag check. The head follower of the box (follow_heads.sh) sees a
save at its optimizer file, so it sees the pair only when the 2 files are whole. The S3 names stay on the box.
With --wait, it waits for the whole pair in S3 (a check each 120 s). Exit 0: the pair is on the box.
  python3 seed_save_to_head_box.py <run> <root@ip> <port> <k> [--wait] [--box-h /workspace/cf513]
"""
import argparse
import shlex
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} seed: {message}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("box", help="the ssh target, root@<ip>")
    p.add_argument("port")
    p.add_argument("k", type=int, help="the step of the save, in thousands")
    p.add_argument("--box-h", default="/workspace/cf513", help="the folder of the runs on the box")
    p.add_argument("--wait", action="store_true", help="wait for the whole pair in S3")
    a = p.parse_args()
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(a.box, a.port)
    prefix = S.ckpt_prefix(a.run, "cf-513")
    folder = f"{a.box_h}/{a.run}/checkpoints"
    while True:
        held = S.s3_objects(client, prefix)
        name = S.last_saves(a.run, held).get(a.k)
        if name or not a.wait:
            break
        time.sleep(120)
    if not name:
        raise SystemExit(f"no whole pair of {a.run} at {a.k}k in s3://{S.BUCKET}/{prefix}/")
    pair = {name: name, S.optimizer_of(name): S.optimizer_of(name)}
    on_box = box.run(f"ls {shlex.quote(folder)}").stdout.split()
    if all(n in on_box for n in pair) and all(S.same_on_box(box, f"{folder}/{n}", held[n]) for n in pair):
        log(f"{name[:-4]}: the pair was on the box before, each ETag = the S3 object")
        return
    S.pair_to_box(box, client, prefix, held, folder, pair)
    log(f"{name[:-4]}: the pair on the box in {folder}, each ETag = the S3 object")


if __name__ == "__main__":
    main()
