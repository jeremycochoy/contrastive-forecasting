#!/bin/bash
# Put the box tools of #489 in one folder of elisa (default $CF/tools), so that the running tools do
# not need a worktree: setup_box.sh, setup_base_box.sh and start_run.sh of this folder, and
# start_box.sh, pull_box.sh, s3_box_copy.py and hb_check.sh of #482. It refuses a folder that
# exists. The file SOURCE of the folder names the commit and the md5 of each tool.
# The health check: CF=/home/jupyter/cf_runs/cf-489 bash hb_check.sh (it reads $CF/boxes.tsv).
#   bash deploy_tools.sh [<folder>]
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-489}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${1:-$CF/tools}"
[ ! -e "$DIR" ] || { echo "$DIR exists"; exit 2; }
mkdir -p "$DIR"
cp "$HERE"/{setup_box.sh,setup_base_box.sh,start_run.sh} "$DIR/"
cp "$HERE"/../../2026-11-27_paper_ablations/scripts/{start_box.sh,pull_box.sh,s3_box_copy.py,hb_check.sh} "$DIR/"
{ echo "commit $(git -C "$HERE" rev-parse HEAD), $(git -C "$HERE" status --porcelain -- "$HERE" | wc -l) changed files"
  cd "$DIR" && md5sum ./*.sh ./*.py; } > "$DIR/SOURCE"
echo "$(date -u +%FT%TZ) $DIR: $(head -n 1 "$DIR/SOURCE")"
