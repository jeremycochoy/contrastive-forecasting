#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the records of one stop of [L9-Fixed] on the branch (stop_commit_av.sh of runner/box_av for
# cf-513bk). In order: an rsync of the files of the stop from the box to the elisa run folder ($CF/<run>/: results_box/, eval/<k>k/, heads/,
# logs_box/), as the puller; the copy to the results folder of the report (eval/<k>k/, the gzip of the head losses CSV in heads/, the logs
# of the stop in logs_cf-513bk_<k>k/); bk_stop_table.py (stop_<k>k.md and scores.csv); a commit message with the 3 scores; commit_bk.sh.
# It prints the line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_bk.sh <k>
set -euo pipefail
K=${1:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; H=/workspace/cf513; SHA=756450d0
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN
RES=$CF/runner/wt_box_bk/reports/2026-12-01_timestral_backbone/results; D=$RES/$RUN
B=root@122.117.118.68; P=39007
XS="ssh -p $P -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$E/results_box" "$E/eval" "$E/heads" "$E/logs_box"
timeout 600 rsync -a -e "$XS" "$B:$H/$RUN/results/" "$E/results_box/" < /dev/null
timeout 900 rsync -a --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --include='end' --exclude='*' \
  -e "$XS" "$B:$H/$RUN/eval/" "$E/eval/" < /dev/null
timeout 900 rsync -a --include='*/' --include='*_final.pth' --include='*.csv' --include='*.done' --exclude='*' -e "$XS" "$B:$H/$RUN/heads/" "$E/heads/" < /dev/null
timeout 600 rsync -a -e "$XS" "$B:$H/$RUN/logs/" "$E/logs_box/" < /dev/null
for c in ts ts_c8192 ts_c1024; do
  [ "$(cat "$E/eval/${K}k/${c}_$SHA/end" 2> /dev/null)" = ok ] || { echo "FAIL: eval/${K}k/${c}_$SHA/end is not ok on elisa"; exit 2; }
done
save=$(sed -n 's/^save //p' "$E/heads/${K}k.done"); head=$(sed -n 's/^head //p' "$E/heads/${K}k.done")
name=$(basename "$save" .pth)
mkdir -p "$D/eval/${K}k" "$D/heads" "$D/logs_cf-513bk_${K}k"
for c in ts ts_c8192 ts_c1024; do rsync -a "$E/eval/${K}k/${c}_$SHA" "$D/eval/${K}k/"; done
gzip -c "$E/heads/checkpoints/${name}_resblock_losses.csv" > "$D/heads/${name}_resblock_losses.csv.gz"
for f in "head_${K}k.log" "head${K}_rows.tsv" stops_gpu1.log score_loop.log; do [ -e "$E/logs_box/$f" ] && cp -p "$E/logs_box/$f" "$D/logs_cf-513bk_${K}k/"; done
for f in "$E/logs_box/head${K}_gpu.csv" "$E"/logs_box/score${K}_*_gpu.csv; do [ -e "$f" ] && gzip -c "$f" > "$D/logs_cf-513bk_${K}k/$(basename "$f").gz"; done
line=$(python3 "$W/bk_stop_table.py" "$K" "$RES")
msg=$(mktemp)
printf '%s\n\n%s\n\n%s\n' "cf#513: the ${K}k stop of [L9-Fixed] on cf-513bk" \
  "GM-MASE / GM-CRPS at the contexts $line. The head: train_head.py of $SHA (D2Z 15k, the Hub stream), the scores: the Timestral decode with score.py of $SHA. stop_${K}k.md compares the run with [L9] and [E+Lrep] at the same step." \
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" > "$msg"
bash "$W/commit_bk.sh" "$msg"
rm -f "$msg"
echo "SCORES ${K}k: $line"
