#!/bin/bash
# cf#513, 2026-12-25: stop_commit_bk.sh for the 3 boxes of [L9-Fixed]: the heads run on cf-513bl, the scores on cf-513bk (10k) or cf-513bm (20k,
# 40k). In order: an rsync of the files of the stop from the scores box to the elisa run folder ($CF/<run>/: results_box/, eval/<k>k/,
# heads/ and the logs: logs_box_cf-513bk/ for cf-513bk, logs_box/ for cf-513bm, the folder of its puller); the copy to the results folder of
# the report (eval/<k>k/, the gzip of the head losses CSV in heads/, the head logs of cf-513bl in logs_cf-513bl_<k>k/, the score logs in
# logs_<scores box>_<k>k/); bk_stop_table.py (stop_<k>k.md and scores.csv); a commit message with the 3 scores; commit_bk.sh. It prints the
# line of the 3 scores (for the PR comment and the message to the orchestrator).
#   bash stop_commit_box.sh <k> <bk|bm>
set -euo pipefail
K=${1:?}; WHERE=${2:?}; CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; H=/workspace/cf513; SHA=756450d0
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN
RES=$CF/runner/wt_box_bk/reports/2026-12-01_timestral_backbone/results; D=$RES/$RUN
case $WHERE in
  bk) B=root@122.117.118.68; P=39007; LB=cf-513bk; LOGS=$E/logs_box_cf-513bk ;;
  bm) B=root@199.126.134.31; P=46920; LB=cf-513bm; LOGS=$E/logs_box ;;
  *) echo "the scores box: bk or bm"; exit 2 ;;
esac
XS="ssh -p $P -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=30 -o BatchMode=yes -o LogLevel=ERROR"
mkdir -p "$E/results_box" "$E/eval" "$E/heads" "$LOGS"
rs() { local t; for t in 1 2 3; do timeout 900 rsync -a "$@" < /dev/null && return 0; sleep 20; done; return 1; }
rs -e "$XS" "$B:$H/$RUN/results/" "$E/results_box/"
rs --include='*/' --include='*.csv' --include='*.txt' --include='*.log' --include='tries' --include='end' --exclude='*' -e "$XS" "$B:$H/$RUN/eval/" "$E/eval/"
rs --include='*/' --include='*_final.pth' --include='*.csv' --include='*.done' --exclude='*' -e "$XS" "$B:$H/$RUN/heads/" "$E/heads/"
rs -e "$XS" "$B:$H/$RUN/logs/" "$LOGS/"
for c in ts ts_c8192 ts_c1024; do
  [ "$(cat "$E/eval/${K}k/${c}_$SHA/end" 2> /dev/null)" = ok ] || { echo "FAIL: eval/${K}k/${c}_$SHA/end is not ok on elisa"; exit 2; }
done
head=$(sed -n 's/^head //p' "$E/heads/${K}k.done"); hname=$(basename "$head" _final.pth)
mkdir -p "$D/eval/${K}k" "$D/heads" "$D/logs_cf-513bl_${K}k" "$D/logs_${LB}_${K}k"
for c in ts ts_c8192 ts_c1024; do rsync -a "$E/eval/${K}k/${c}_$SHA" "$D/eval/${K}k/"; done
gzip -c "$E/heads/checkpoints/${hname}_losses.csv" > "$D/heads/${hname}_losses.csv.gz"
for f in "head_${K}k.log" "head${K}_rows.tsv" heads_bl.log; do [ -e "$E/logs_box_cf-513bl/$f" ] && cp -p "$E/logs_box_cf-513bl/$f" "$D/logs_cf-513bl_${K}k/"; done
[ -e "$E/logs_box_cf-513bl/head${K}_gpu.csv" ] && gzip -c "$E/logs_box_cf-513bl/head${K}_gpu.csv" > "$D/logs_cf-513bl_${K}k/head${K}_gpu.csv.gz"
for f in stops_gpu1.log score_loop.log; do [ -e "$LOGS/$f" ] && cp -p "$LOGS/$f" "$D/logs_${LB}_${K}k/"; done
for f in "$LOGS"/score${K}_*_gpu.csv; do [ -e "$f" ] && gzip -c "$f" > "$D/logs_${LB}_${K}k/$(basename "$f").gz"; done
line=$(python3 "$W/bk_stop_table.py" "$K" "$RES")
msg=$(mktemp)
printf '%s\n\n%s\n\n%s\n' "cf#513: the ${K}k stop of [L9-Fixed] (the head on cf-513bl, the scores on $LB)" \
  "GM-MASE / GM-CRPS at the contexts $line. The head: train_head.py of $SHA (D2Z 15k, the Hub stream, cf-513bl), the scores: the Timestral decode with score.py of $SHA ($LB). stop_${K}k.md compares the run with [L9] and [E+Lrep] at the same step." \
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" > "$msg"
bash "$W/commit_bk.sh" "$msg"
rm -f "$msg"
echo "SCORES ${K}k: $line"
