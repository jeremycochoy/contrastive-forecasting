#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 00:50 UTC: the heads run on cf-513bl, the 3 scores on GPU 1 of cf-513bk): the
# scores of the stops of [L9-Fixed] on one GPU of cf-513bk (GPU 1), one job at a time. For each stop of STOPS (run.env: 10 20 40; an argument
# gives other stops), in order: wait for heads/<k>k.done (relay_bl.sh writes it when the head final of cf-513bl is on this box, md5
# checked), then the 3 scores of score_one.sh, one after the other: ts (the context 32,768), ts_c8192, ts_c1024. nvidia-smi samples the GPU
# of each score (logs/score<k>_<label>_gpu.csv). A score with eval/<k>k/<label>_<sha8>/end = ok is skipped. The log lines go to
# logs/stops_gpu1.log, in the format of stops_gpu1_bk.sh (SCORE START, SCORE END, STOP COMPLETE).
#   cd <run folder> && CUDA_VISIBLE_DEVICES=1 setsid -f nohup bash scores_gpu1_bk.sh ["<stops>"] >> logs/stops_gpu1.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G=${CUDA_VISIBLE_DEVICES:?give the GPU in CUDA_VISIBLE_DEVICES}
source "$R/run.env"
source "$R/score.env"
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
[ $# -ge 1 ] && STOPS=$1
LABELS="ts ts_c8192 ts_c1024"
SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
log() { echo "$(date -u +%FT%TZ) stops (GPU $G): $*"; }
log "start (scores only, the heads run on cf-513bl): $RUN, stops $STOPS, score code $SCORE_CODE, labels $LABELS"
for k in $STOPS; do
  until [ -s "$R/heads/${k}k.done" ]; do sleep 30; done
  log "${k}k: heads/${k}k.done: $(sed -n 's/^head //p' "$R/heads/${k}k.done")"
  for label in $LABELS; do
    [ "$(cat "$R/eval/${k}k/${label}_$SHA/end" 2> /dev/null)" = ok ] && { log "${k}k $label: scored before"; continue; }
    log "SCORE START ${k}k $label"
    nohup setsid nvidia-smi -i "$G" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
      > "$R/logs/score${k}_${label}_gpu.csv" 2>&1 < /dev/null &
    smi=$!
    bash "$R/score_one.sh" "$k" "$label" >> "$R/logs/score_loop.log" 2>&1
    kill "$smi" 2> /dev/null
    peak=$(awk -F', ' '$3 ~ /^[0-9]+$/ {if ($3 + 0 > m) m = $3 + 0} END {print m + 0}' "$R/logs/score${k}_${label}_gpu.csv")
    log "SCORE END ${k}k $label: $(cat "$R/eval/${k}k/${label}_$SHA/end" 2> /dev/null) (peak GPU memory $peak MiB)"
  done
  log "STOP COMPLETE ${k}k"
done
log "end: stops $STOPS"
