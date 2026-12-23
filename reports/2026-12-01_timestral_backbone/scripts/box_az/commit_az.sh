#!/bin/bash
# cf#513, 2026-12-22: commit_ax.sh of box_ax (runner [17c306]) for cf-513az: only the box, the port, the label and the folder change.
# cf#513, 2026-12-22 (run_ablation_brief.md): commit_aw.sh of box_aw for cf-513az, in the worktree wt_box_az (a detached HEAD, so the
# index of wt_sigrege01 and of the other worktrees stay apart; no job reads this worktree). In order: the copy of the tool scripts to
# scripts/box_az/ (no logs, no staged folders), the token scan, the commit of results/<the runs of the rows that have results>,
# results/boxes_2026-12-22/box_record_cf-513az.txt and scripts/box_az with the message of the file <msg>, the rebase on the branch head
# (fetch, then rebase: no pull), the STE lint of the changed files, the push to the branch (3 tries: a push that fails gets a new fetch
# and rebase).
#   bash commit_az.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_az; R=$CF/runner/wt_box_az; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
source "$W/lib_az.sh"
mkdir -p "$R/$P/scripts/box_az/box"
cp -p "$W"/*.sh "$W"/*.py "$W"/rows_az.tsv "$W"/tonk_bookings.txt "$W"/RUNNER_NOTES.md "$R/$P/scripts/box_az/"
cp -p "$W"/box/*.sh "$R/$P/scripts/box_az/box/"
cd "$R"
paths=("$P/scripts/box_az")
for r in $(all_rows) $(extra_ids); do n=$(run_of "$r"); [ -e "$P/results/$n" ] && paths+=("$P/results/$n"); done   # 00:4x UTC: also the extra runs ([BN], SC64, SC128b)
[ -e "$P/results/boxes_2026-12-22/box_record_cf-513az.txt" ] && paths+=("$P/results/boxes_2026-12-22/box_record_cf-513az.txt")
[ -e "$P/results/boxes_2026-12-22/logs_cf-513az" ] && paths+=("$P/results/boxes_2026-12-22/logs_cf-513az")
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_az.txt 2>&1 || { tail -n 8 /tmp/lint_box_az.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
