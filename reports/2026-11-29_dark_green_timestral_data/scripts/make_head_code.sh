#!/bin/bash
# Make the score code folder of the run (#489) on elisa: the score code of dark green
# (hp64/ff/code) with the patch from HEAD_BASE to HEAD_SHA in src, experiments and reports,
# as make_head_code.sh of #482 does. HEAD_BASE, 2736f022, records the files of hp64/ff/code.
# The patch of branch run/cf-489-heads is the one of ff_code_f14b0a5e (#482: the follower that
# tries a failed head or score again) plus the empty token (#489). The folder gets an empty
# token file in place of the token of hp64/ff/code: no token leaves elisa.
#   HEAD_SHA=<sha> [HEAD_BASE=<sha>] bash make_head_code.sh
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-489}"
REPO="${REPO:-/home/jupyter/contrastive-forecasting}"
HC="${HC:-/home/jupyter/cf_runs/hp64/ff/code}"
SHA="$(git -C "$REPO" rev-parse "${HEAD_SHA:?HEAD_SHA: the patch commit}")"
BASE="$(git -C "$REPO" rev-parse "${HEAD_BASE:-2736f022}")"
DIR="$CF/ff_code_${SHA:0:8}"
[ ! -e "$DIR" ] || { echo "$DIR exists"; exit 2; }
rsync -a --exclude '__pycache__' --exclude 'hf_token.txt' "$HC/" "$DIR/"
git -C "$REPO" diff "$BASE" "$SHA" -- src experiments reports | (cd "$DIR" && patch -p1 --forward --no-backup-if-mismatch --quiet)
for f in $(git -C "$REPO" diff --name-only "$BASE" "$SHA" -- src experiments reports); do
  cmp -s <(git -C "$REPO" show "$SHA:$f") "$DIR/$f" || { echo "ABORT: $f differs from $SHA"; exit 2; }
done
echo "$(cat "$HC/DEPLOYED_COMMIT") + #489 patch $SHA" > "$DIR/DEPLOYED_COMMIT"
: > "$DIR/experiments/hf_token.txt"
sum=$(cd "$DIR" && find . -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32)
echo "$(date -u +%FT%TZ) $DIR: $HC with the patch $SHA, md5 of the tree $sum"
