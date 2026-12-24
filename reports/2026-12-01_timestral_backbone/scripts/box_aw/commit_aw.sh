#!/bin/bash
# cf#513, 2026-12-22 (run_box_aw_blue_small_brief.md): commit_av.sh of box_av for cf-513aw, in the worktree wt_box_aw (a detached HEAD,
# so the index of wt_sigrege01 and of the other worktrees stay apart). In order: the copy of the tool scripts to scripts/box_aw/, the
# token scan, the commit of results/<[SC64] and [SC128b]>, results/boxes_2026-12-22/box_record_cf-513aw.txt and scripts/box_aw with
# the message of the file <msg>, the rebase on the branch head (fetch, then rebase: no pull), the STE lint of the changed files, the
# push to the branch (3 tries: a push that fails gets a new fetch and rebase).
#   bash commit_aw.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_aw; R=$CF/runner/wt_box_aw; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUNS="timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
mkdir -p "$R/$P/scripts/box_aw/box"
cp -p "$W"/*.sh "$W"/*.py "$W"/tonk_bookings.txt "$R/$P/scripts/box_aw/"
cp -p "$W"/box/*.sh "$R/$P/scripts/box_aw/box/"
cd "$R"
paths=("$P/scripts/box_aw")
for r in $RUNS; do [ -e "$P/results/$r" ] && paths+=("$P/results/$r"); done
[ -e "$P/results/boxes_2026-12-22/box_record_cf-513aw.txt" ] && paths+=("$P/results/boxes_2026-12-22/box_record_cf-513aw.txt")
[ -e "$P/results/boxes_2026-12-22/logs_cf-513aw" ] && paths+=("$P/results/boxes_2026-12-22/logs_cf-513aw")
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_aw.txt 2>&1 || { tail -n 8 /tmp/lint_box_aw.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
