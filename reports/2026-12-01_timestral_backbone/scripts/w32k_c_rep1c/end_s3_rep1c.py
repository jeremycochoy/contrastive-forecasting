"""cf#513, 2026-12-21 (runner 2): the end copy and the S3 complete check of the elisa run of run_w32k_c_rep1c_elisa_brief.md
("At the end: each file in S3"), as the fb32 run has them (logs_to_s3_aq.py and s3_complete_check.py of tools_sigrege01,
for a run folder on elisa: elisa reads its own files, no box). Prefix: s3://model.artifacts/manual/cf_runs/cf-513/<run>/.

send: each file below goes up in one PUT, so that its S3 ETag is the MD5 of the elisa file. The script checks the ETag. A key
that holds an object with the same size and MD5 stays. Each new object adds a line to <run folder>/s3_record.tsv.
  - logs/: the losses CSV, train.log, supervise.log, stop_at.log of the trainer.
  - eval/<k>k/<label>_<sha>/: gift_eval_results/{summary.txt,all_results.csv,context.txt}, score.log, tries.
  - heads/: each head final and its optimizer file (s3_loop.sh sends the finals only).
check: S3 must hold each file below with the MD5 of the elisa file. It writes the result, and exit code 0 when complete.
  - ckpt/: each backbone save, the optimizer files of the stops and of the newest save, the _final pair when it exists.
  - heads/, eval/ and logs/: the files of send.
  The other .pth files of elisa are not in S3 by design: the optimizer files of the other saves, the head saves before the
  final. The script counts them by class.
    /home/jupyter/rnd/.venv/bin/python3 end_s3_rep1c.py send|check [--stops "10 20 40 60 80"]
"""
import argparse
import hashlib
import os
import re
import sys
import time

import boto3
from botocore.config import Config

BUCKET, REGION, CARD = "model.artifacts", "us-west-2", "cf-513"
RUN = "timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k"
D = f"/home/jupyter/cf_runs/cf-513/elisa_train/{RUN}"
SHA, LABELS = "e2c14843", ("ts", "ts_c8192", "ts_c1024")
EVAL_FILES = ("gift_eval_results/summary.txt", "gift_eval_results/all_results.csv", "gift_eval_results/context.txt",
              "score.log", "tries")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def held_objects(s3, prefix):
    held = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix + "/"):
        for o in page.get("Contents", []):
            held[o["Key"]] = (o["Size"], o["ETag"].strip('"'))
    return held


def other_files(stops):
    """(local path, key) of logs/, eval/ and heads/."""
    prefix = f"manual/cf_runs/{CARD}/{RUN}"
    out = [(f"{D}/checkpoints/{RUN}_losses.csv", f"{prefix}/logs/{RUN}_losses.csv")]
    out += [(f"{D}/logs/{n}", f"{prefix}/logs/{n}") for n in ("train.log", "supervise.log", "stop_at.log")]
    for k in sorted(stops):
        for lab in LABELS:
            for f in EVAL_FILES:
                p = f"{D}/eval/{k}k/{lab}_{SHA}/{f}"
                if os.path.exists(p):
                    out.append((p, f"{prefix}/eval/{k}k/{lab}_{SHA}/{f}"))
    hd = f"{D}/heads/checkpoints"
    for n in sorted(os.listdir(hd)) if os.path.isdir(hd) else []:
        if re.fullmatch(re.escape(RUN) + r"(?:_r\d+)?_\d+k_resblock(?:_r\d+)?_final(?:_optimizer)?\.pth", n):
            out.append((f"{hd}/{n}", f"{prefix}/heads/{n}"))
    return out


def ckpt_files(stops):
    """(local path, key) of the saves that S3 must hold, and the other .pth names of checkpoints/."""
    prefix = f"manual/cf_runs/{CARD}/{RUN}"
    ck = f"{D}/checkpoints"
    names = sorted(os.listdir(ck))
    pat = re.compile(re.escape(RUN) + r"(?:_r(\d+))?_(\d+)k\.pth")
    saves = {}
    for n in names:
        m = pat.fullmatch(n)
        if m and n[:-4] + "_optimizer.pth" in names:
            saves[(int(m.group(2)), int(m.group(1) or 1))] = n
    newest = max(saves)
    must = [n for _, n in sorted(saves.items())]
    must += [n[:-4] + "_optimizer.pth" for key, n in sorted(saves.items()) if key[0] in stops or key == newest]
    must += [n for n in names if re.fullmatch(re.escape(RUN) + r"(?:_r\d+)?_final(?:_optimizer)?\.pth", n)]
    rest = [n for n in names if n.endswith(".pth") and n not in must]
    return [(f"{ck}/{n}", f"{prefix}/ckpt/{n}") for n in must], rest


def send(s3, stops):
    prefix = f"manual/cf_runs/{CARD}/{RUN}"
    held = held_objects(s3, prefix)
    bad = sent = 0
    for path, key in other_files(stops):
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
        sent += 1
        with open(f"{D}/s3_record.tsv", "a") as rec:
            rec.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{key}\t{size}\t{etag}\n")
        print(f"sent {key[len(prefix) + 1:]} ({size} bytes, ETag = MD5)", flush=True)
    print(f"send: {sent} sent, {bad} failed", flush=True)
    return 1 if bad else 0


def check(s3, stops):
    prefix = f"manual/cf_runs/{CARD}/{RUN}"
    held = held_objects(s3, prefix)
    must, rest = ckpt_files(stops)
    others = other_files(stops)
    bad = 0
    for path, key in must + others:
        if key not in held:
            print(f"NOT IN S3: {key[len(prefix) + 1:]}")
            bad += 1
        elif held[key] != (os.path.getsize(path), md5(path)):
            print(f"S3 HOLDS OTHER BYTES: {key[len(prefix) + 1:]}")
            bad += 1
    groups = {"ckpt": must, "heads": [x for x in others if "/heads/" in x[1]],
              "eval": [x for x in others if "/eval/" in x[1]], "logs": [x for x in others if "/logs/" in x[1]]}
    hd = f"{D}/heads/checkpoints"
    head_rest = [n for n in (os.listdir(hd) if os.path.isdir(hd) else []) if n.endswith(".pth")
                 and f"{prefix}/heads/{n}" not in {k for _, k in others}]
    print(f"{RUN}: S3 = elisa for {len(must) + len(others) - bad} of {len(must) + len(others)} files: "
          + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))
    print(f"{RUN}: not in S3 by design, optimizer files of the other saves: "
          f"{sum(1 for n in rest if n.endswith('k_optimizer.pth'))}")
    print(f"{RUN}: not in S3 by design, head saves before the final (and their optimizer files): {len(head_rest)}")
    odd = [n for n in rest if not n.endswith("k_optimizer.pth")]
    if odd:
        print(f"{RUN}: OTHER FILES (not classed): {odd}")
        bad += len(odd)
    print(f"{RUN}: {'COMPLETE' if bad == 0 else f'NOT COMPLETE ({bad} problems)'}")
    return 0 if bad == 0 else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("send", "check"))
    p.add_argument("--stops", default="10 20 40 60 80")
    a = p.parse_args()
    stops = {int(s) for s in a.stops.split()}
    s3 = boto3.client("s3", region_name=REGION, config=Config(retries={"max_attempts": 10}))
    return send(s3, stops) if a.mode == "send" else check(s3, stops)


if __name__ == "__main__":
    sys.exit(main())
