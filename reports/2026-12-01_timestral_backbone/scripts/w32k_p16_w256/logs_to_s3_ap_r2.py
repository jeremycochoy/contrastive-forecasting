"""cf#513, 2026-12-18: logs_to_s3_ap.py for the resume of run C on cf-513ap: its losses CSV is <run>_r2_losses.csv. The text of
logs_to_s3_ap.py: logs_to_s3.py for cf-513ap (R32). The losses CSV and the logs of the trainer of a run to S3, as the 8k EMA-ramp runs have them
(s3://model.artifacts/manual/cf_runs/cf-513/<run>/logs/): <run>_losses.csv, train.log, supervise.log and stop_at.log. The box
sends each file in one PUT (a presigned URL on the input of curl, never on a command line or in a log), so the S3 ETag is the
md5 of the file: the script checks it against the md5 of the box file. A key that holds an object with that md5 stays.
    python3 logs_to_s3.py <run> [<run> ...]
"""
import shlex
import sys
import time

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402

BOX, PORT, H = "root@71.185.123.229", "40653", "/workspace/cf513"


def log(message):
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {message}", flush=True)


def main():
    client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
    box = S.Box(BOX, PORT)
    bad = 0
    for run in sys.argv[1:]:
        for path in (f"{H}/{run}/checkpoints/{run}_r2_losses.csv", f"{H}/{run}/logs/train.log", f"{H}/{run}/logs/supervise.log",
                     f"{H}/{run}/logs/stop_at.log"):
            key = f"manual/cf_runs/cf-513/{run}/logs/{path.rsplit('/', 1)[1]}"
            out = box.run(f"md5sum {shlex.quote(path)}").stdout.split()
            if not out:
                log(f"{key}: NO FILE on the box")
                bad += 1
                continue
            md5 = out[0]
            held = S.head(client, key)
            if held is not None and held[1] == md5:
                log(f"{key}: in S3 before, ETag = md5 {md5}")
                continue
            if held is not None:
                log(f"{key}: S3 holds another object (ETag {held[1]}, md5 of the box {md5}): not written")
                bad += 1
                continue
            code, error = S.curl_on_box(box, f"-T {shlex.quote(path)}", S.put_url(client, key))
            held = S.head(client, key)
            ok = code == 0 and held is not None and held[1] == md5
            bad += not ok
            log(f"{key}: {'ETag = md5' if ok else 'FAIL'} {md5} ({held[0] if held else 0} bytes; curl exit code {code} {error})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
