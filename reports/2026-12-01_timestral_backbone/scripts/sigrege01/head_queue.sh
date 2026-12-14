#!/bin/bash
# The head queue of the second stage of cf#513 on the head box cf-513t (the order of the orchestrator of 2026-12-14
# 18:0x UTC: the heads in stop order, one at a time). For each stop K of STOPS, in order, it waits until the puller of the
# stop before (stage2_box/logs/pull_<k>k_cf-513t.log) has "end: the stop is complete" (the head final in S3 and the 2
# scores on elisa), and until the S3 record of the run names the pair of K. Then it runs stage2_save.sh K (the pair from
# S3 with md5 = ETag, the head with --covariates, the 2 scores, the puller of K). It prints one line for each event.
#   HBOX=root@<ip> HPORT=<port> FIRST_PREV=10 STOPS="20 40 60 80" setsid -f nohup bash head_queue.sh >> <log> 2>&1 < /dev/null
set -uo pipefail
HBOX="${HBOX:?}"; HPORT="${HPORT:?}"; STOPS="${STOPS:?}"; PREV="${FIRST_PREV:?}"
RUN=timestral_w8192_align_rep1c_cov_d2z80k; CF=/home/jupyter/cf_runs/cf-513; POLL="${POLL:-120}"
log() { echo "$(date -u +%FT%TZ) head queue: $*"; }
log "start: stops $STOPS on $HBOX -p $HPORT, after the stop $PREV"
for K in $STOPS; do
  until grep -q 'end: the stop is complete' "$CF/stage2_box/logs/pull_${PREV}k_cf-513t.log" 2> /dev/null; do sleep "$POLL"; done
  log "the ${PREV}k stop is complete on cf-513t"
  until grep -q -E "/${RUN}_${K}k_optimizer\.pth$" "$CF/$RUN/s3_box_record.tsv" 2> /dev/null; do sleep "$POLL"; done
  log "the ${K}k pair is in S3: stage2_save.sh $K"
  out=$(HBOX=$HBOX HPORT=$HPORT bash "$CF/runner/stage2_save.sh" "$K" 2>&1)
  echo "$out" | tail -n 4
  echo "$out" | grep -q "the head of ${K}k runs on cf-513t" || { log "FAILED: stage2_save.sh $K did not start the head; end"; exit 2; }
  PREV=$K
done
log "end: the last stop $PREV started"
