"""cf#513, 2026-12-16: the S3 check of the heads of run_phase2_stops_brief.md ("Each head final and its optimizer file in S3,
md5 = ETag"). For each stop of the run: the head final and its optimizer file of heads/checkpoints/ on the box are in S3
under <run>/heads/ with the bytes of the box file (S3 ETag = the ETag that the box computes), and the elisa copy of the
head final ($CF/<run>/heads/checkpoints/) has the md5 of the S3 object. Exit code 0 when all pass.
    python3 s3_heads_check.py <run> <root@ip> <port> "<stops>" [--box-h /workspace/cf513]
"""
import argparse
import hashlib
import re
import sys

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402

CF = "/home/jupyter/cf_runs/cf-513"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("box")
    p.add_argument("port")
    p.add_argument("stops")
    p.add_argument("--box-h", default="/workspace/cf513")
    a = p.parse_args()
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(a.box, a.port)
    folder = f"{a.box_h}/{a.run}/heads/checkpoints"
    names = box.run(f"ls {folder}").stdout.split()
    held = S.s3_objects(client, f"manual/cf_runs/cf-513/{a.run}/heads")
    bad = 0
    for k in a.stops.split():
        want = re.compile(re.escape(a.run) + r"(?:_r\d+)?_" + k + r"k_resblock(?:_r\d+)?_final(?:_optimizer)?\.pth")
        found = sorted(n for n in names if want.fullmatch(n))
        if len(found) != 2:
            print(f"{k}k: the box has {found}, not a head final and its optimizer file")
            bad += 1
            continue
        for n in found:
            if n not in held or not S.same_on_box(box, f"{folder}/{n}", held[n]):
                print(f"{k}k: {n}: NOT IN S3 with the bytes of the box")
                bad += 1
            else:
                print(f"{k}k: {n}: in S3, ETag {held[n][1]} = the box file")
        final = [n for n in found if n.endswith("_final.pth")][0]
        local = f"{CF}/{a.run}/heads/checkpoints/{final}"
        try:
            same = md5(local) == held[final][1]
        except (OSError, KeyError):
            same = False
        print(f"{k}k: the elisa copy of {final}: {'same md5' if same else 'MISSING OR OTHER BYTES'}")
        bad += 0 if same else 1
    print(f"{a.run}: heads of {a.stops}: {'COMPLETE' if bad == 0 else f'NOT COMPLETE ({bad} problems)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
