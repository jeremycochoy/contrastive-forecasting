#!/bin/bash
# cf#513, 2026-12-21 (run_box_as_sphere_brief.md): commit_ar.sh of box_ar for cf-513as, in the worktree wt_box_as (a detached HEAD, so
# the index of wt_sigrege01, where runner 2 commits, and of wt_box_ar stay apart). In order: the copy of the tool scripts to
# scripts/box_as/, the token scan, the commit of results/<the 2 sphere runs>, results/boxes_2026-12-21/box_record_cf-513as.txt and
# scripts/box_as with the message of the file <msg>, the rebase on the branch head (fetch, then rebase: no pull), the STE lint of
# the changed files, the push to the branch (3 tries: a push that fails gets a new fetch and rebase).
#   bash commit_as.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_as; R=$CF/runner/wt_box_as; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUNS="timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
# The stops of runs of other boxes that this box scores (the shared head queue): their stop records only.
FOREIGN="timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
mkdir -p "$R/$P/scripts/box_as/box"
cp -p "$W"/*.sh "$W"/*.py "$R/$P/scripts/box_as/"
cp -p "$W"/box/*.sh "$R/$P/scripts/box_as/box/"
cd "$R"
paths=("$P/scripts/box_as")
for r in $RUNS; do [ -e "$P/results/$r" ] && paths+=("$P/results/$r"); done
for r in $FOREIGN; do for f in "$P"/results/$r/stop_*k.md "$P"/results/$r/eval "$P"/results/$r/heads "$P"/results/$r/logs_cf-513as_*k; do [ -e "$f" ] && paths+=("$f"); done; done
[ -e "$P/results/boxes_2026-12-21/box_record_cf-513as.txt" ] && paths+=("$P/results/boxes_2026-12-21/box_record_cf-513as.txt")
[ -e "$P/results/boxes_2026-12-21/logs_cf-513as" ] && paths+=("$P/results/boxes_2026-12-21/logs_cf-513as")
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_as.txt 2>&1 || { tail -n 8 /tmp/lint_box_as.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
