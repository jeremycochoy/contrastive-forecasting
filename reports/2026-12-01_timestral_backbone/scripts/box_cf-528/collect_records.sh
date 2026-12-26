#!/usr/bin/env bash
# cf#513: copy the raw files of [S64+Lrep] and [S64-muP-1.45M] into their results folders (records_small_runs_brief.md
# of the cf#513 orchestrator, 2026-12-25). The sources on elisa: the cf-528e copy $CF/<run>/ (the trainers and the lrep
# 10k head), the cf-528f copy $CF/box_cf-528f/<run>/ (the 7 other heads) and the logs of the cf#528 runner ($LOGS).
# The script copies only, and it fails at the first missing file. The losses CSV files go in gzip. The per-config results
# (gift_eval_results/ of each eval folder) stay in the elisa copies: .gitignore excludes gift_eval_results/.
#     bash collect_records.sh <results folder>
set -euo pipefail
RESULTS=$1
CF=/home/jupyter/cf_runs/cf-513
LOGS=/home/jupyter/cf_runs/cf-528/runner4/logs
SHA=4f5f4dc7
LREP=timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
MUP=timestral_w32768_d128h4_l3_align_cov_rep0_sphere_mups64_p16_scratch_emaramp_b64_fb64_d2z80k

put() {  # put <source> <target>: copy with the time of the source, make the folder
  mkdir -p "$(dirname "$2")"
  cp -p "$1" "$2"
}

for run in "$LREP" "$MUP"; do
  if [ "$run" = "$LREP" ]; then tag=lrep; else tag=mup; fi
  E=$CF/$run
  F=$CF/box_cf-528f/$run
  D=$RESULTS/$run
  for k in 10 20 40 80; do
    if [ "$run" = "$LREP" ] && [ "$k" = 10 ]; then S=$E; else S=$F; fi
    for label in ts ts_c8192 ts_c1024; do
      src=$S/eval/${k}k/${label}_$SHA
      dst=$D/eval/${k}k/${label}_$SHA
      put "$src/score.log" "$dst/score.log"
      put "$src/tries" "$dst/tries"
    done
    csvf=$S/heads/checkpoints/${run}_${k}k_resblock_losses.csv
    mkdir -p "$D/heads"
    gzip -9 -n -c "$csvf" > "$D/heads/${run}_${k}k_resblock_losses.csv.gz"
  done
  gzip -9 -n -c "$E/checkpoints/${run}_losses.csv" > "$D/${run}_losses.csv.gz"
  for f in run.env score.env run.sh supervise.sh stop_at.sh oom_guard.sh follow_heads.sh score_one.sh net_peers.py; do
    put "$E/$f" "$D/run_folder_cf-528e/$f"
  done
  for f in train.log supervise.log stop_at.log stop_at_check.txt oom_guard.log events.log trainer.gpu trainer.end run.end; do
    put "$E/logs/$f" "$D/logs_cf-528e/$f"
  done
  if [ "$run" = "$LREP" ]; then
    for f in follow_heads.log head_10k.log score_loop.log; do put "$E/logs/$f" "$D/logs_cf-528e/$f"; done
  fi
  for f in md5_record.tsv s3_record.tsv md5_check.txt; do put "$E/$f" "$D/logs_cf-528e/$f"; done
  for f in events.log follow_heads.log score_loop.log run.end trainer.end; do put "$F/logs/$f" "$D/logs_cf-528f/$f"; done
  for f in "$F"/logs/head_*k.log; do put "$f" "$D/logs_cf-528f/$(basename "$f")"; done
  for f in md5_record.tsv s3_record.tsv md5_check.txt; do put "$F/$f" "$D/logs_cf-528f/$f"; done
  put "$LOGS/args_check_$tag.txt" "$D/logs_elisa/args_check_$tag.txt"
  put "$LOGS/make_run4_$tag.log" "$D/logs_elisa/make_run4_$tag.log"
  put "$LOGS/events_elisa_$tag.log" "$D/logs_elisa/events_elisa_$tag.log"
  put "$LOGS/pull_$tag.log" "$D/logs_elisa/pull_${tag}_cf-528e.log"
  put "$LOGS/cf-528f/pull_$tag.log" "$D/logs_elisa/pull_${tag}_cf-528f.log"
  put "$LOGS/audit_s3_${tag}_cf-528e.txt" "$D/logs_elisa/audit_s3_${tag}_cf-528e.txt"
  put "$LOGS/cf-528f/audit_s3_$tag.txt" "$D/logs_elisa/audit_s3_${tag}_cf-528f.txt"
  put "$LOGS/s3_record_wrong_prefix_$tag.tsv" "$D/logs_elisa/s3_record_wrong_prefix_$tag.tsv"
  if [ "$run" = "$MUP" ]; then put "$LOGS/mup_check_0k.txt" "$D/logs_elisa/mup_check_0k.txt"; fi
done
put "$LOGS/s3_wrong_prefix_delete.txt" "$RESULTS/$LREP/logs_elisa/s3_wrong_prefix_delete.txt"
put "$LOGS/s3_wrong_prefix_delete.txt" "$RESULTS/$MUP/logs_elisa/s3_wrong_prefix_delete.txt"
# The logs of the 2 boxes, beside their box records (results/boxes_2026-12-25/box_record_cf-528e.txt and _cf-528f.txt).
B=$RESULTS/boxes_2026-12-25
for f in check_local_copy.log copy_gift.log copy_gift_part_a.log copy_gift_part_b.log; do
  put "$LOGS/box/logs/$f" "$B/logs_cf-528e/$f"
  put "$LOGS/cf-528f/box/logs/$f" "$B/logs_cf-528f/$f"
done
for g in 1 2 3; do put "$LOGS/gpu_tests/gpu_tests_${SHA}_gpu$g.log" "$B/logs_cf-528e/gpu_tests_${SHA}_gpu$g.log"; done
for g in 0 1 2 3; do put "$LOGS/cf-528f/gpu_tests/gpu_tests_${SHA}_gpu$g.log" "$B/logs_cf-528f/gpu_tests_${SHA}_gpu$g.log"; done
for f in events.log jobs4.json jobs4.log; do
  put "$LOGS/box/runner4/$f" "$B/logs_cf-528e/$f"
  put "$LOGS/cf-528f/box/runner4/$f" "$B/logs_cf-528f/$f"
done
put "$LOGS/box_first_look_cf-528e.txt" "$B/logs_cf-528e/box_first_look_cf-528e.txt"
put "$LOGS/destroy_cf-528e.log" "$B/logs_cf-528e/destroy_cf-528e.log"
put "$LOGS/box_first_look_cf-528f.txt" "$B/logs_cf-528f/box_first_look_cf-528f.txt"
for f in setup_box4.log start4f.log destroy_cf-528f.log; do put "$LOGS/cf-528f/$f" "$B/logs_cf-528f/$f"; done
echo "collect_records: done"
