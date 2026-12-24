"""Check that S3 holds the saves and the heads of a stopped run of cf#513, before the box loses its
.pth files (runner brief, round 3, phase A). Read only on the box and on S3.

S3 must hold, each with the bytes of the box file (S3 ETag = the ETag that the box computes):
  - each backbone save <run>[_r<n>]_<k>k.pth of checkpoints/.
  - the optimizer file of the newest stop, and of each step of --keep-optimizer (default: 100) when the
    box has it (s3_box_copy.py keeps only these optimizer files). Round 6 of the runner (the stop at
    80k): --stops "10 25 50 75 80" --keep-optimizer "75 100", for the 75k and the 80k optimizer files.
  - each head final <save>_resblock[_r<n>]_final.pth of heads/checkpoints/, and its copy on elisa
    ($CF/<run>/heads/checkpoints/) must have the same md5.
  - the files <run>[_r<n>]_final.pth and <run>[_r<n>]_final_optimizer.pth, which train.py writes after its last step.
The other .pth files of the box are not in S3 by design: the optimizer files of the other saves, and
the head files before the final. The script lists them by class. Exit code 0 when S3 holds all the
files above, else 1.
    python3 s3_complete_check.py <run> <box> <port> [--stops "10 25 50 75 100"] [--keep-optimizer "100"]
"""
import argparse
import hashlib
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    p.add_argument("--stops", default="10 25 50 75 100")
    p.add_argument("--keep-optimizer", default="100", help="the steps of the other optimizer files that S3 keeps")
    p.add_argument("--box-h", default="/workspace/cf513")
    p.add_argument("--card", default="cf-513")
    a = p.parse_args()
    import boto3
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(a.box, a.port)
    run, stops = a.run, {int(s) for s in a.stops.split()}
    ckpt, heads = f"{a.box_h}/{run}/checkpoints", f"{a.box_h}/{run}/heads/checkpoints"
    names = [n for n in box.run(f"ls {shlex.quote(ckpt)}").stdout.split() if n.endswith(".pth")]
    head_names = [n for n in box.run(f"ls {shlex.quote(heads)}").stdout.split() if n.endswith(".pth")]
    in_ckpt = S.s3_objects(client, S.ckpt_prefix(run, a.card))
    in_heads = S.s3_objects(client, f"manual/cf_runs/{a.card}/{run}/heads")

    backbones = sorted((n for n in names if S.checkpoint_order(run, n)), key=lambda n: S.checkpoint_order(run, n))
    found = S.stop_saves(run, names, stops)
    kept = {int(s) for s in a.keep_optimizer.replace(",", " ").split()}
    keep = [S.optimizer_of(found[k]) for k in sorted(found) if k == max(found) or k in kept]
    finals = S.head_finals(run, head_names)
    last = sorted(n for n in names if re.fullmatch(re.escape(run) + r"(_r\d+)?_final(_optimizer)?\.pth", n))
    must = [(ckpt, n, in_ckpt) for n in backbones + keep + last] + [(heads, n, in_heads) for n in finals]
    bad = 0
    for folder, n, held in must:
        if n not in held:
            print(f"NOT IN S3: {n}")
            bad += 1
        elif not S.same_on_box(box, f"{folder}/{n}", held[n]):
            print(f"S3 HOLDS OTHER BYTES: {n} (S3 {held[n]})")
            bad += 1
    for n in finals:
        local = f"{CF}/{run}/heads/checkpoints/{n}"
        if not os.path.exists(local) or n not in in_heads or md5(local) != in_heads[n][1]:
            print(f"ELISA COPY NOT THE S3 BYTES: {local}")
            bad += 1
    rest = sorted(set(names + head_names) - set(backbones + keep + last + finals))
    classes = {
        "optimizer files of the other saves": [n for n in rest if n.startswith(run) and n.endswith("k_optimizer.pth")
                                               and "_resblock" not in n],
        "head files before the final (and head optimizer files)": [n for n in rest if "_resblock" in n],
    }
    other = sorted(set(rest) - {n for v in classes.values() for n in v})
    in_s3_only = sorted(set(in_ckpt) - set(names)) + sorted(set(in_heads) - set(head_names))
    print(f"{run}: S3 = the box for {len(must) - bad} of {len(must)} files: {len(backbones)} backbones "
          f"({backbones[0]} to {backbones[-1]}), the optimizer files {keep}, {len(finals)} head finals "
          f"(the elisa copies: same md5)" + (f", the files of the last step {last}" if last else ""))
    for k, v in classes.items():
        print(f"{run}: not in S3 by design, {k}: {len(v)}")
    if other:
        print(f"{run}: OTHER FILES (not classed): {other}")
        bad += len(other)
    if in_s3_only:
        print(f"{run}: S3 objects with no box file: {in_s3_only}")
    print(f"{run}: {'COMPLETE' if bad == 0 else f'NOT COMPLETE ({bad} problems)'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
