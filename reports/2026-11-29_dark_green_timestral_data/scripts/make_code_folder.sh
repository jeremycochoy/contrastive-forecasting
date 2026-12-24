#!/bin/bash
# Make the code folder of the run (#489) on elisa: the src/ folder and the trainer folder of
# the run commit (git archive). The layout is the one of #482 (make_code_folder.sh), so the
# run scripts and setup_box.sh use it the same way. The token file is empty: the trainer
# then reads GiftEvalPretrain with no Hugging Face token (the anonymous limit).
#   SHA=<run commit> bash make_code_folder.sh
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-489}"
REPO="${REPO:-/home/jupyter/contrastive-forecasting}"
SHA="${SHA:?SHA: the run commit (branch run/cf-489-timestral-mix)}"
DIR="$CF/code_$(git -C "$REPO" rev-parse --short=8 "$SHA")"
[ ! -e "$DIR" ] || { echo "$DIR exists"; exit 2; }
mkdir -p "$DIR"
git -C "$REPO" archive "$SHA" src experiments/2026-04-27_freq-embedding/scripts | tar -x -C "$DIR"
: > "$DIR/experiments/hf_token.txt"
sum=$(cd "$DIR" && find . -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32)
echo "$(date -u +%FT%TZ) $DIR: commit $(git -C "$REPO" rev-parse "$SHA"), md5 of the tree $sum"
