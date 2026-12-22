#!/bin/bash
# cf#513, 2026-12-21 (run_box_at_heads_brief.md): commit_as.sh of box_as for the head box cf-513at, in the worktree wt_box_at (a detached
# HEAD, so the index of wt_sigrege01, where runner 2 commits, and of wt_box_as and wt_box_ar stay apart). In order: the copy of the
# tool scripts to scripts/box_at/, the token scan, the commit of the results of the runs of this box (only the files of this box:
# stop_<k>k.md, eval/<k>k/, heads/, logs_cf-513at_<k>k/; the runners that own the runs keep scores.csv),
# results/boxes_2026-12-21/box_record_cf-513at.txt and scripts/box_at with the message of the file <msg>, the rebase on the branch
# head (fetch, then rebase: no pull), the STE lint of the changed files, the push to the branch (3 tries: a push that fails gets a
# new fetch and rebase).
#   bash commit_at.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_at; R=$CF/runner/wt_box_at; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUNS="timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
mkdir -p "$R/$P/scripts/box_at/box"
cp -p "$W"/*.sh "$W"/*.py "$R/$P/scripts/box_at/"
cp -p "$W"/box/*.sh "$W"/box/*.py "$R/$P/scripts/box_at/box/"
cd "$R"
paths=("$P/scripts/box_at")
for r in $RUNS; do
  for f in "$P/results/$r"/stop_*k.md "$P/results/$r"/eval "$P/results/$r"/heads "$P/results/$r"/logs_cf-513at_*k; do
    [ -e "$f" ] && paths+=("$f")
  done
done
[ -e "$P/results/boxes_2026-12-21/box_record_cf-513at.txt" ] && paths+=("$P/results/boxes_2026-12-21/box_record_cf-513at.txt")
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_at.txt 2>&1 || { tail -n 8 /tmp/lint_box_at.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
