#!/bin/bash
# The S3 copies of #489 from end to end (s3_box_copy.py with the options of start_run.sh), on the
# S3 of the runs, with a local folder as the box (fake_box/ of #482). As check_box_copy_s3.sh of
# #482, curl runs here with the presigned URLs of the tool. The run name is r1_box_copy_check: the
# check writes small torch files under s3://model.artifacts/manual/cf_runs/cf-489/<name>/ckpt/ and
# deletes them at its exit. It stops with exit code 1 at the first check that fails.
#   1. copy: the saves at 5, 10, 125 and 150k. S3 gets each backbone, and the optimizer files of
#      125k (kept) and of 150k (the newest stop).
#   2. copy: a save at 166k. Its pair goes to S3, the optimizer file of 150k leaves S3, and the one
#      of 125k stays.
#   3. copy on a new box, with an empty record, whose folder holds only the 166k pair: the
#      optimizer file of 125k stays in S3.
#   4. init: the 125k pair from S3 in the init/ folder of the cooldown on a new box, the same bytes.
#   5. init again: it refuses a box that holds the save.
#   6. no output holds a presigned URL.
#   bash check_box_copy_s3.sh <work folder>
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$HERE/../../2026-11-27_paper_ablations/scripts"
W="$(mkdir -p "${1:?the work folder}" && cd "$1" && pwd)"
RUN=r1_box_copy_check; COOLDOWN=${RUN}_cd125to1em6; CARD=cf-489
PREFIX="manual/cf_runs/$CARD/$RUN/ckpt"
PY="${PY:-/home/jupyter/rnd/.venv/bin/python3}"  # boto3
export REAL_RSYNC="$(command -v rsync)" PATH="$TOOLS/fake_box:$PATH" FAKE_LOG="$W/fake.log"
CKPT="$W/box/$RUN/ckpt"; INIT="$W/box2/$COOLDOWN/init"; OUT="$W/out.log"
ok() { echo "ok: $*"; }
no() { echo "FAILED: $*"; exit 1; }
tool() { "$PY" "$TOOLS/s3_box_copy.py" "$@" >> "$OUT" 2>&1; }

s3() {  # <names|clean>: the file names under the prefix, or delete these objects only
  "$PY" - "$PREFIX" "$1" <<'PY'
import sys, boto3
prefix, what = sys.argv[1:]
assert prefix == "manual/cf_runs/cf-489/r1_box_copy_check/ckpt", prefix
client = boto3.client("s3")
pages = client.get_paginator("list_objects_v2").paginate(Bucket="model.artifacts", Prefix=prefix + "/")
keys = [item["Key"] for page in pages for item in page.get("Contents", [])]
if what == "names":
    print(" ".join(sorted(key.rsplit("/", 1)[1] for key in keys)))
else:
    for key in keys:
        client.delete_object(Bucket="model.artifacts", Key=key)
PY
}

save() {  # the files of the save at $1 thousand steps on the box
  python3 -c 'import sys, torch; [torch.save({"step": int(sys.argv[1]), "file": p}, p) for p in sys.argv[2:]]' \
    "$1" "$CKPT/${RUN}_$1k.pth" "$CKPT/${RUN}_$1k_optimizer.pth"
}

copy() {  # <box folder> <record>
  tool copy "$RUN" root@box 22 --stops "10 25 50 75 100 125 150 166" --box-h "$1" \
    --record "$2" --card "$CARD" --keep-optimizer 125 --every-save
}

init() {
  tool init "$RUN" root@box 22 --box-h "$W/box2" --card "$CARD" --step 125 --to-run "$COOLDOWN"
}

want() {  # the sorted list of files
  printf '%s\n' "$@" | LC_ALL=C sort | paste -sd' '
}

trap 's3 clean' EXIT
s3 clean
mkdir -p "$CKPT"
for k in 5 10 125 150; do save $k; done
copy "$W/box" "$W/record.tsv"
[ "$(s3 names)" = "$(want ${RUN}_{5,10,125,150}k.pth ${RUN}_{125,150}k_optimizer.pth)" ] || no "step 1: S3 holds $(s3 names)"
ok "step 1: the 4 backbones and the optimizer files of 125k and 150k in S3"
save 166 && copy "$W/box" "$W/record.tsv"
[ "$(s3 names)" = "$(want ${RUN}_{5,10,125,150,166}k.pth ${RUN}_{125,166}k_optimizer.pth)" ] || no "step 2: S3 holds $(s3 names)"
ok "step 2: the 166k pair in S3, the optimizer file of 150k deleted, the one of 125k kept"
mkdir -p "$W/box3/$RUN/ckpt" && cp "$CKPT/${RUN}"_166k*.pth "$W/box3/$RUN/ckpt/"
copy "$W/box3" "$W/record3.tsv"
[ "$(s3 names)" = "$(want ${RUN}_{5,10,125,150,166}k.pth ${RUN}_{125,166}k_optimizer.pth)" ] || no "step 3: S3 holds $(s3 names)"
ok "step 3: a new box with only the 166k pair keeps the optimizer file of 125k in S3"
mkdir -p "$W/box2" && echo "run $COOLDOWN code check" > "$W/box2/setup_done_$COOLDOWN"
init || no "step 4: the init failed"
for f in "${RUN}_125k.pth" "${RUN}_125k_optimizer.pth"; do
  cmp -s "$CKPT/$f" "$INIT/$f" || no "step 4: $f differs on the new box"
done
[ "$(LC_ALL=C ls "$INIT" | paste -sd' ')" = "$(want ${RUN}_125k.pth ${RUN}_125k_optimizer.pth)" ] || no "step 4: init/ holds $(ls "$INIT")"
ok "step 4: the 125k pair in the init/ folder of the cooldown, the same bytes"
init && no "step 5: a second init ended with code 0"
ok "step 5: no init on a box that holds the save"
! grep -q "X-Amz-Signature" "$OUT" "$W/fake.log" || no "step 6: an output holds a presigned URL"
ok "step 6: no output holds a presigned URL"
cat "$OUT"
s3 clean
[ -z "$(s3 names)" ] || no "the check files stay in S3: $(s3 names)"
ok "S3 holds no file of $RUN at the end"
