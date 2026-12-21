#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): commit_rep1c.sh of w32k_c_rep1c for the small runs. In order: the copy of
# the tool scripts of w32k_small to scripts/w32k_small/, the run files of each small run folder to results/<run>/run_folder/
# (run.env, score.env, the 2 wrappers and their modules, elisa_jobs.sh) when results/<run> exists, the token scan, the
# commit of these paths with the message of the file <msg>, the rebase on the branch head (fetch, then rebase: no pull), the
# STE lint of the changed files, the push.
#   bash commit_small.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/w32k_small; R=$CF/runner/wt_sigrege01; P=reports/2026-12-01_timestral_backbone
mkdir -p "$R/$P/scripts/w32k_small"
cp -p "$W"/*.sh "$W"/*.py "$R/$P/scripts/w32k_small/"
paths=("$P/scripts/w32k_small")
for TAG in S64 S128 S64S S128S; do
  source "$W/small_env.sh"
  [ -d "$R/$P/results/$RUN" ] || continue
  mkdir -p "$R/$P/results/$RUN/run_folder"
  for f in run.env score.env train_lookahead.py data_wait.py head_lookahead.py head_memlog.py elisa_jobs.sh; do
    if [ -e "$D/$f" ]; then cp -p "$D/$f" "$R/$P/results/$RUN/run_folder/"; fi
  done
  paths+=("$P/results/$RUN")
done
cd "$R"
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git fetch -q origin
git add "${paths[@]}"
git commit -q -F "$MSG"
git rebase -q origin/feature/contrastive-forecasting-513-sigrege01
./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_small.txt 2>&1 || { tail -n 8 /tmp/lint_small.txt; echo "LINT FAIL: no push"; exit 2; }
git push -q origin HEAD:feature/contrastive-forecasting-513-sigrege01
git log --oneline -1 | cut -c1-120
