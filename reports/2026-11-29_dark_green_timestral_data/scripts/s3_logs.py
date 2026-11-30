"""The logs of the base run of #489 and of its cooldown in S3, and the record of their S3 objects
(results/s3_saves.txt).

upload  Puts each log of one run (--run, the base run by default) in
        s3://model.artifacts/manual/cf_runs/cf-489/<run>/logs/, each one in one request with its
        Content-MD5, thus the ETag is the md5 of the bytes. The losses CSV and train.log go as gzip
        (mtime 0: the same file gives the same bytes). Then it reads each object again
        (head_object) and stops when its size or its ETag is not that of the bytes.
record  Writes results/s3_saves.txt with one part for each run of RUNS: each object of <run>/ckpt/
        and <run>/logs/ (key, bytes, ETag), with the source of each log and a new check of its
        ETag, then the load checks of the orchestrator (scripts/s3_pair_check.py is a copy of its
        script).

The follower folder of the cooldown holds the head logs of the base run too. A head log
(waves/<wave>/train.log) goes with the run whose eval folder its jobs.jsonl names.
The sources on elisa are read only. Needs boto3 (the default client, region us-west-2), for
example /home/jupyter/rnd/.venv/bin/python3 s3_logs.py upload --run <run>.

Usage: s3_logs.py {upload,record} [--run <run>] [--out <report folder>]
"""
import argparse
import base64
import gzip
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CF = Path("/home/jupyter/cf_runs/cf-489")
RUN = "g166b_w320e6f6_timestral_mix"
RUN_CD = RUN + "_cd125to1em6"
BUCKET, REGION = "model.artifacts", "us-west-2"
# {run: (its follower folder in CF/ff, the log of the follower on the box, the load checks of the
# orchestrator in CF/orchestrator/s3_check)}. The base folder holds an early copy of
# follow_tsmix_cd_box.log: the full one is in the folder of the cooldown.
RUNS = {RUN: ("results_box_tsmix", "follow_tsmix_box.log", ("check_125k.txt", "check_166k.txt")),
        RUN_CD: ("results_box_tsmix_cd", "follow_tsmix_cd_box.log", ("check_cd_166k.txt",))}


def prefix(run):
    return f"manual/cf_runs/cf-489/{run}"


def follower_logs(run):
    """The names of the logs of the follower of a run."""
    return [f"follow_{run}.log", RUNS[run][1], "heads.log", "stops.log", "scores.log"]


def checks(run, cf=None):
    """The load checks of the orchestrator for a run."""
    cf = CF if cf is None else cf
    return [cf / "orchestrator" / "s3_check" / name for name in RUNS[run][2]]


def waves(follower, run):
    """The head log of each stop of the run: waves/<wave>/train.log when the jobs.jsonl of the wave
    saves to the eval folder of the run. A head log with no jobs.jsonl stops the script."""
    out = []
    for path in sorted(follower.glob("waves/multi_bb*/train.log")):
        jobs = path.parent / "jobs.jsonl"
        if not jobs.is_file():
            raise SystemExit(f"no file {jobs}: the run of {path} is not known")
        if f"/eval/{run}_bb" in jobs.read_text():
            out.append(path)
    return out


def logs(cf=None, run=RUN):
    """[(source, key, gzip)] of each log of the run."""
    cf = CF if cf is None else cf
    mirror, follower = cf / run, cf / "ff" / RUNS[run][0]
    out = [(mirror / "ckpt" / f"{run}_losses.csv", f"{run}_losses.csv.gz", True),
           (mirror / "ckpt" / f"{run}_latent_drift.csv", f"{run}_latent_drift.csv", False),
           (mirror / "ckpt" / f"{run}_attn_amplitude.csv", f"{run}_attn_amplitude.csv", False),
           (mirror / "logs_box" / "train.log", "train.log.gz", True),
           (mirror / "logs_box" / "supervise.log", "supervise.log", False)]
    out += [(follower / name, f"follower/{name}", False) for name in follower_logs(run)]
    out += [(path, f"follower/{path.relative_to(follower)}", False)
            for path in waves(follower, run)]
    return [(source, f"{prefix(run)}/logs/{key}", gz) for source, key, gz in out]


def payload(source, gz):
    """The bytes that go to S3."""
    data = Path(source).read_bytes()
    return gzip.compress(data, compresslevel=9, mtime=0) if gz else data


def upload(client, files):
    """Put each file, then stop when the object in S3 is not the bytes that went."""
    for source, key, gz in files:
        if not Path(source).is_file():
            raise SystemExit(f"no file {source}")
    for source, key, gz in files:
        body = payload(source, gz)
        md5 = hashlib.md5(body)
        client.put_object(Bucket=BUCKET, Key=key, Body=body,
                          ContentMD5=base64.b64encode(md5.digest()).decode())
        head = client.head_object(Bucket=BUCKET, Key=key)
        etag = head["ETag"].strip('"')
        if head["ContentLength"] != len(body) or etag != md5.hexdigest():
            raise SystemExit(f"{key}: S3 holds {head['ContentLength']} bytes with the ETag {etag}, "
                             f"not {len(body)} bytes with the md5 {md5.hexdigest()}")
        print(f"{key}\t{len(body)}\t{etag}\tfrom {source}{' (gzip)' if gz else ''}")


def natural(key):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", key)]


def listing(client, prefix):
    """[(key, bytes, ETag)] of each object under the prefix, in the order of the steps."""
    out, token = [], {}
    while True:
        page = client.list_objects_v2(Bucket=BUCKET, Prefix=prefix, **token)
        out += [(o["Key"], o["Size"], o["ETag"].strip('"')) for o in page.get("Contents", [])]
        if not page.get("IsTruncated"):
            return sorted(out, key=lambda row: natural(row[0]))
        token = {"ContinuationToken": page["NextContinuationToken"]}


def record(client, files, checks, run=RUN):
    """The text of the part of one run in results/s3_saves.txt. A log with an ETag that is not the
    md5 of its source stops the script."""
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = [f"# The S3 objects of {run} (#489): bucket {BUCKET}, region {REGION}, the default boto3 "
           f"client, read {when} (scripts/s3_logs.py record).",
           "# The ETag of an object in one part is the md5 of its bytes."]
    saves = listing(client, f"{prefix(run)}/ckpt/")
    out += ["", f"## s3://{BUCKET}/{prefix(run)}/ckpt/: {len(saves)} objects", "key\tbytes\tETag"]
    out += [f"{key}\t{size}\t{etag}" for key, size, etag in saves]
    source = {key: (path, gz) for path, key, gz in files}
    found = listing(client, f"{prefix(run)}/logs/")
    out += ["", f"## s3://{BUCKET}/{prefix(run)}/logs/: {len(found)} objects "
            "(scripts/s3_logs.py upload)", "key\tbytes\tETag\tsource on elisa"]
    for key, size, etag in found:
        if key not in source:
            raise SystemExit(f"{key}: an object with no source in the list of the logs")
        path, gz = source[key]
        if etag != hashlib.md5(payload(path, gz)).hexdigest():
            raise SystemExit(f"{key}: the ETag {etag} is not the md5 of {path}")
        out.append(f"{key}\t{size}\t{etag}\t{path}{' (gzip, mtime 0)' if gz else ''}")
    missing = sorted(set(source) - {key for key, _, _ in found})
    if missing:
        raise SystemExit(f"not in S3: {', '.join(missing)}")
    for check in checks:
        out += ["", f"## The load check of the orchestrator: {check}"]
        out += Path(check).read_text().splitlines()
    return "\n".join(out) + "\n"


def main(argv=None, client=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("upload", "record"))
    p.add_argument("--run", choices=list(RUNS), default=RUN,
                   help="the run of the upload (record writes each run)")
    p.add_argument("--out", type=Path, default=HERE.parent, help="the report folder")
    a = p.parse_args(argv)
    if client is None:
        import boto3
        client = boto3.client("s3", region_name=REGION)
    if a.command == "upload":
        upload(client, logs(run=a.run))
        return
    parts = [record(client, logs(run=run), checks(run), run) for run in RUNS]
    path = a.out / "results" / "s3_saves.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
