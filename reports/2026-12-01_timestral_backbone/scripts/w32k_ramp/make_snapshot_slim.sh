#!/bin/bash
# make_snapshot.sh of tools_sigrege01 with one change (cf-513am, 2026-12-16: the elisa uplink near 0.4 MB/s): the sparse
# rule also drops reports/ (no code file reads it). The text of make_snapshot.sh:
# The frozen code of a reviewed sha of cf#513: a detached worktree of the main checkout at
# $CF/code_<sha8>, with the sparse rule '/*' '!/experiments/' (round 1 made code_f7afc6e3 and
# code_f1038995 so). It refuses a folder that exists. It prints the commit, the file count and the md5
# of the tree (the formula of setup_box.sh: no .git, no __pycache__), and the md5 of the run files.
# setup_box.sh copies the folder to the box and compares the md5 of the tree.
#   bash make_snapshot.sh <sha>
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
REPO="${REPO:-/home/jupyter/contrastive-forecasting}"
SHA=$(git -C "$REPO" rev-parse --verify "${1:?}^{commit}")
DIR="$CF/code_${SHA:0:8}"
[ ! -e "$DIR" ] || { echo "$DIR exists"; exit 2; }
git -C "$REPO" worktree add -q --no-checkout --detach "$DIR" "$SHA"
git -C "$DIR" sparse-checkout init --no-cone   # git 2.34: set has no --no-cone option
git -C "$DIR" sparse-checkout set '/*' '!/experiments/' '!/reports/'
git -C "$DIR" checkout -q --detach "$SHA"
[ "$(git -C "$DIR" rev-parse HEAD)" = "$SHA" ] || { echo "HEAD of $DIR is not $SHA"; exit 2; }
[ -z "$(git -C "$DIR" status --porcelain)" ] || { echo "$DIR: git status is not clean"; exit 2; }
[ ! -e "$DIR/experiments" ] && [ ! -e "$DIR/reports" ] || { echo "$DIR holds experiments/ or reports/"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
n=$(cd "$DIR" && find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print | wc -l)
echo "$(date -u +%FT%TZ) $DIR: commit $SHA ($(git -C "$DIR" log -1 --format=%s | cut -c1-80))"
echo "sparse rule: $(git -C "$DIR" sparse-checkout list | paste -sd' '), git status clean, no experiments/"
echo "md5 of the tree ($n files, no .git, no __pycache__): $(cd "$DIR" && bash -c "$SUMS")"
(cd "$DIR" && md5sum train.py train_head.py score.py data.py model.py loss.py timestral_blocks.py gift_pretrain_index.json.gz)
