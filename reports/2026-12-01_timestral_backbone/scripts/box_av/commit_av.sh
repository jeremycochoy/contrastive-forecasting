#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): commit_as.sh of box_as for cf-513av, in the worktree wt_box_av (a detached HEAD, so the
# index of wt_sigrege01 and of the other worktrees stay apart). In order: the copy of the tool scripts to scripts/box_av/, the token
# scan, the commit of results/<[F] and [F+Lrep]>, results/boxes_2026-12-22/box_record_cf-513av.txt and scripts/box_av with the message
# of the file <msg>, the rebase on the branch head (fetch, then rebase: no pull), the STE lint of the changed files, the push to the
# branch (3 tries: a push that fails gets a new fetch and rebase).
#   bash commit_av.sh <file with the commit message>
set -euo pipefail
MSG=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; R=$CF/runner/wt_box_av; P=reports/2026-12-01_timestral_backbone
BR=feature/contrastive-forecasting-513-sigrege01
RUNS="timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01 timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed2 timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3"
# The stops of runs of other boxes that this box scores (the shared head queue): their stop records only.
FOREIGN=""
mkdir -p "$R/$P/scripts/box_av/box"
cp -p "$W"/*.sh "$W"/*.py "$W"/tonk_bookings.txt "$R/$P/scripts/box_av/"
cp -p "$W"/box/*.sh "$R/$P/scripts/box_av/box/"
cd "$R"
paths=("$P/scripts/box_av")
for r in $RUNS; do [ -e "$P/results/$r" ] && paths+=("$P/results/$r"); done
for r in $FOREIGN; do for f in "$P"/results/$r/stop_*k.md "$P"/results/$r/eval "$P"/results/$r/heads "$P"/results/$r/logs_cf-513av_*k; do [ -e "$f" ] && paths+=("$f"); done; done
for b in av bb bc; do [ -e "$P/results/boxes_2026-12-22/box_record_cf-513$b.txt" ] && paths+=("$P/results/boxes_2026-12-22/box_record_cf-513$b.txt"); done
for b in bd be bg bh bi bj; do [ -e "$P/results/boxes_2026-12-23/box_record_cf-513$b.txt" ] && paths+=("$P/results/boxes_2026-12-23/box_record_cf-513$b.txt"); done
[ -e "$P/results/boxes_2026-12-22/logs_cf-513av" ] && paths+=("$P/results/boxes_2026-12-22/logs_cf-513av")
[ -e "$P/results/boxes_2026-12-22/eval_to_s3_cf-513av.txt" ] && paths+=("$P/results/boxes_2026-12-22/eval_to_s3_cf-513av.txt")
if grep -rlE 'hf_[A-Za-z0-9]{20,}' "${paths[@]}"; then echo "A TOKEN IN THE FILES: no commit"; exit 2; fi
git add "${paths[@]}"
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -q -F "$MSG"
for t in 1 2 3; do
  git fetch -q origin
  git rebase -q "origin/$BR"
  ./.vale/ste-lint.sh --changed origin/experiments > /tmp/lint_box_av.txt 2>&1 || { tail -n 8 /tmp/lint_box_av.txt; echo "LINT FAIL: no push"; exit 2; }
  git push -q origin "HEAD:$BR" && { git log --oneline -1 | cut -c1-120; exit 0; }
  echo "push try $t failed: fetch and rebase again"; sleep 10
done
echo "PUSH FAIL after 3 tries"; exit 2
