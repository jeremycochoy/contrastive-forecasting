#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): commit_at.sh of box_at for the box cf-513au, in the worktree wt_box_au (a detached HEAD, so
# the index of wt_sigrege01 and of the worktrees of the other runners stay apart). In order: the copy of the tool scripts to
# scripts/box_au/, the token scan, the commit of the files of this box ([S64] and [S128]: stop_<k>k.md, scores.csv, eval/<k>k/, heads/,
# logs_cf-513au_<k>k/; [S128]: start_record.txt, run_folder_cf-513au/, end_record.txt; results/boxes_2026-12-21/box_record_cf-513au.txt)
# with the message of the file <msg>, the rebase on the branch head (fetch, then rebase: no pull), the STE lint of the changed files, the
# push to the branch (3 tries: a push that fails gets a new fetch and rebase).
#   bash commit_au.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; R=$CF/runner/wt_box_au; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUNS="timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
# The runs of the shared head queue (head_claims/README.md, rule 6: the stop record of each stop that this box scores): only the files
# of this box change (stop_<k>k.md, eval/<k>k/, heads/, logs_cf-513au_<k>k/); the files of the owners stay as in the branch.
RUNS="$RUNS timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k"
mkdir -p "$R/$P/scripts/box_au/box"
cp -p "$W"/*.sh "$W"/*.py "$R/$P/scripts/box_au/"
cp -p "$W"/box/*.sh "$W"/box/*.py "$R/$P/scripts/box_au/box/"
cd "$R"
paths=("$P/scripts/box_au")
for r in $RUNS; do
  for f in "$P/results/$r"/stop_*k.md "$P/results/$r"/scores.csv "$P/results/$r"/eval "$P/results/$r"/heads "$P/results/$r"/logs_cf-513au_*k \
           "$P/results/$r"/start_record.txt "$P/results/$r"/run_folder_cf-513au "$P/results/$r"/end_record.txt \
           "$P/results/$r"/logs_box "$P/results/$r"/"$r"_losses.csv.gz "$P/results/$r"/s3_complete_check.txt; do
    [ -e "$f" ] && paths+=("$f")
  done
done
[ -e "$P/results/boxes_2026-12-21/box_record_cf-513au.txt" ] && paths+=("$P/results/boxes_2026-12-21/box_record_cf-513au.txt")
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_au.txt 2>&1 || { tail -n 8 /tmp/lint_box_au.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
