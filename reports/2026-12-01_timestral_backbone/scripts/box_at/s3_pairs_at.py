"""cf#513, 2026-12-21 (run_box_at_heads_brief.md): the whole save pairs in S3 for the dispatcher of the head box cf-513at (jobs_at.sh).
For each argument <run>:<k>,<k>,...: one line "<run> <k> <backbone name>" for each stop k whose backbone and optimizer file are
both in s3://model.artifacts/manual/cf_runs/cf-513/<run>/ckpt/ (s3_box_copy.last_saves: the last start of a step wins, as in the
seeder seed_save_to_head_box.py). An S3 object exists only when its upload is whole.
    python3 s3_pairs_at.py <run>:<k>,<k> [<run>:<k> ...]
"""
import sys

sys.path.insert(0, "/home/jupyter/cf_runs/cf-513/tools_sigrege01")
import boto3  # noqa: E402
import s3_box_copy as S  # noqa: E402

client = boto3.client("s3", region_name=S.REGION, config=S.signing_config())
for spec in sys.argv[1:]:
    run, ks = spec.split(":")
    want = {int(k) for k in ks.split(",") if k}
    held = S.s3_objects(client, S.ckpt_prefix(run, "cf-513"))
    for k, name in sorted(S.last_saves(run, held).items()):
        if k in want:
            print(run, k, name)
