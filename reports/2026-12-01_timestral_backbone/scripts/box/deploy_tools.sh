#!/bin/bash
# Put the box tools of cf#513 in one folder of elisa (default $CF/tools), so that the running tools do
# not depend on a worktree. It refuses a folder that exists. The file SOURCE names the folder of the
# tools and the md5 of each tool.
#   bash deploy_tools.sh [<folder>]
set -euo pipefail
CF="${CF:-/home/jupyter/cf_runs/cf-513}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${1:-$CF/tools}"
[ ! -e "$DIR" ] || { echo "$DIR exists"; exit 2; }
mkdir -p "$DIR/run_folder"
cp "$HERE"/*.sh "$HERE"/*.py "$HERE"/gift_eval_files.tsv "$DIR/"
cp "$HERE"/run_folder/*.sh "$DIR/run_folder/"
{ echo "from $HERE, $(date -u +%FT%TZ)"
  cd "$DIR" && md5sum ./*.sh ./*.py ./gift_eval_files.tsv ./run_folder/*.sh; } > "$DIR/SOURCE"
echo "$(date -u +%FT%TZ) $DIR: $(wc -l < "$DIR/SOURCE") lines in SOURCE"
