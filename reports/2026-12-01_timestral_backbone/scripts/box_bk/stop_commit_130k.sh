#!/bin/bash
# cf#513, 2026-12-25: the records of the 130k stop of [L9-Fixed] (the head on cf-513bm GPU 0, the 3 scores on cf-513bm GPU 1: Plan B on elisa was
# cancelled by the user) and of the end of the run on the branch. In order: the copy to the results folder of the report (eval/130k/, the gzip of
# the head losses CSV in heads/, the head and score logs of cf-513bm in logs_cf-513bm_130k/, the one check score of elisa of Plan B in
# logs_elisa_check/);
# bk_stop_table.py for each stop (10, 20, 40, 80, 130: the sentence of the boxes of all stops); plot_l9fixed.py; end_record_bk.sh; the copy
# of the S3 checks; commit_bk.sh. It prints the line of the 3 scores of 130k.
#   bash stop_commit_130k.sh
set -euo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; SHA=756450d0
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; E=$CF/$RUN; ES=$E/elisa_scores
RES=$CF/runner/wt_box_bk/reports/2026-12-01_timestral_backbone/results; D=$RES/$RUN
for c in ts ts_c8192 ts_c1024; do
  [ "$(cat "$E/eval/130k/${c}_$SHA/end" 2> /dev/null)" = ok ] || { echo "FAIL: eval/130k/${c}_$SHA/end is not ok"; exit 2; }
done
mkdir -p "$D/eval/130k" "$D/heads" "$D/logs_cf-513bm_130k" "$D/logs_elisa_check"
for c in ts ts_c8192 ts_c1024; do rsync -a "$E/eval/130k/${c}_$SHA" "$D/eval/130k/"; done
gzip -c "$E/heads/checkpoints/${RUN}_r2_130k_resblock_losses.csv" > "$D/heads/${RUN}_r2_130k_resblock_losses.csv.gz"
for f in head_130k.log head130_rows.tsv heads_bm.log supervise.log stop_at.log stops_gpu1.log stops_gpu0.log score_loop.log; do [ -e "$E/logs_box/$f" ] && cp -p "$E/logs_box/$f" "$D/logs_cf-513bm_130k/"; done
[ -e "$E/logs_box/head130_gpu.csv" ] && gzip -c "$E/logs_box/head130_gpu.csv" > "$D/logs_cf-513bm_130k/head130_gpu.csv.gz"
for f in "$E"/logs_box/score130_*_gpu.csv; do gzip -c "$f" > "$D/logs_cf-513bm_130k/$(basename "$f").gz"; done
cp -p "$ES/logs/score_elisa.log" "$D/logs_elisa_check/"
rsync -a "$ES/eval/80k/" "$D/logs_elisa_check/eval_80k/"; cp -p "$ES/results/score_${RUN}_r2_80k_ts_c1024_$SHA.txt" "$D/logs_elisa_check/"
for f in s3_complete_check_cf-513bk.txt s3_complete_check_cf-513bm.txt release2_bm.log release_bm.log scores_130k_elisa.log head_watch_bm.log rate_watch_bm.log events.log runner_actions.log credit.log; do
  [ -e "$L/$f" ] && cp -p "$L/$f" "$D/logs_cf-513bm_130k/"
done
for k in 10 20 40 80; do python3 "$W/bk_stop_table.py" "$k" "$RES" > /dev/null; done
line=$(python3 "$W/bk_stop_table.py" 130 "$RES")
python3 "$W/plot_l9fixed.py" "$RES" "$D/plots" > /dev/null 2>&1
bash "$W/end_record_bk.sh" "$RES"
for f in "$E"/checkpoints/${RUN}*_losses.csv; do gzip -c "$f" > "$D/$(basename "$f").gz"; done
msg=$(mktemp)
printf '%s\n\n%s\n\n%s\n' "cf#513: the 130k stop and the end of [L9-Fixed] (the head and the scores on cf-513bm)" \
  "GM-MASE / GM-CRPS at the contexts $line. The head: train_head.py of $SHA (D2Z 15k, the Hub stream, cf-513bm GPU 0), the scores: the Timestral decode with score.py of $SHA on cf-513bm GPU 1. The end record, the stop records of all stops (the sentence of the boxes), the losses CSV files, the figures." \
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" > "$msg"
bash "$W/commit_bk.sh" "$msg"
rm -f "$msg"
echo "SCORES 130k: $line"
