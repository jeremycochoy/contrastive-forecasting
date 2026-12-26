#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): commit_av.sh of runner/box_av for cf-513bk, in the worktree runner/wt_box_bk (a detached
# HEAD, so the index of the other worktrees stays apart). In order: the copy of the tool scripts to scripts/box_bk/, the token scan, the
# commit of results/<[L9-Fixed]>, results/boxes_2026-12-24/box_record_cf-513bk.txt and scripts/box_bk with the message of the file <msg>,
# the rebase on the branch head (fetch, then rebase: no pull), the STE lint of the changed files, the push to the branch (3 tries: a push
# that fails gets a new fetch and rebase).
#   bash commit_bk.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; R=$CF/runner/wt_box_bk; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k
mkdir -p "$R/$P/scripts/box_bk/box"
cp -p "$W"/*.sh "$W"/*.py "$W"/tonk_bookings.txt "$R/$P/scripts/box_bk/"
cp -p "$W"/box/*.sh "$R/$P/scripts/box_bk/box/"
mkdir -p "$R/$P/scripts/box_bk/box_bl" && cp -p "$CF/box_train_bl/$RUN"/{heads_bl.sh,run.env} "$R/$P/scripts/box_bk/box_bl/"
cd "$R"
paths=("$P/scripts/box_bk")
[ -e "$P/results/$RUN" ] && paths+=("$P/results/$RUN")
[ -e "$P/results/boxes_2026-12-24/box_record_cf-513bk.txt" ] && paths+=("$P/results/boxes_2026-12-24/box_record_cf-513bk.txt")
for b in bl bm; do [ -e "$P/results/boxes_2026-12-25/box_record_cf-513$b.txt" ] && paths+=("$P/results/boxes_2026-12-25/box_record_cf-513$b.txt"); done
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_bk.txt 2>&1 || { tail -n 8 /tmp/lint_box_bk.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
