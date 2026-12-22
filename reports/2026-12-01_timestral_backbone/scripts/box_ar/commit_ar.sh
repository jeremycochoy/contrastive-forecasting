#!/bin/bash
# cf#513, 2026-12-21 (run_box_ar_brief.md): commit_rep1c.sh of w32k_c_rep1c for cf-513ar, in the worktree wt_box_ar (a detached
# HEAD, so the index of wt_sigrege01, where runner 2 commits, stays apart). In order: the copy of the tool scripts to
# scripts/box_ar/, the token scan, the commit of results/<the 3 runs>, results/boxes_2026-12-21 and scripts/box_ar with the
# message of the file <msg>, the rebase on the branch head (fetch, then rebase: no pull), the STE lint of the changed files,
# the push to the branch (3 tries: a push that fails gets a new fetch and rebase).
#   bash commit_ar.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_ar; R=$CF/runner/wt_box_ar; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUNS="timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_cov_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
mkdir -p "$R/$P/scripts/box_ar/box"
cp -p "$W"/*.sh "$W"/*.py "$R/$P/scripts/box_ar/"
cp -p "$W"/box/*.sh "$R/$P/scripts/box_ar/box/"
cd "$R"
paths=("$P/scripts/box_ar")
for r in $RUNS; do [ -e "$P/results/$r" ] && paths+=("$P/results/$r"); done
[ -e "$P/results/boxes_2026-12-21" ] && paths+=("$P/results/boxes_2026-12-21")
for x in "$@"; do [ "$x" = "$MSG" ] || true; done
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_ar.txt 2>&1 || { tail -n 8 /tmp/lint_box_ar.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
