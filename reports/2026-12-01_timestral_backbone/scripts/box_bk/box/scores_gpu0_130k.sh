#!/bin/bash
# cf#513, 2026-12-25 (the order of the orchestrator of about 19:58 UTC: keep all GPUs busy): the 8,192 and the 1,024 scores of the 130k stop
# of [L9-Fixed] on GPU 0 of cf-513bm, one after the other, while scores_gpu1_bk.sh does the 32,768 score on GPU 1. The loop of GPU 1 does
# not do a score again when eval/130k/<label>_<sha8>/end = ok. Thus each score must end on GPU 0 before the 32,768 score ends on GPU 1.
# The gates before each score: the 32,768 score is not at its end (no "SCORE END 130k ts" in logs/stops_gpu1.log), the score is not done,
# and the time is sufficient (the 80k time of the score x 2 ends before DEADLINE, about 2 min before the expected end of the 32,768 score:
# its 80k time was 52 min, its 130k start 19:50:14). If a gate stops a score, the loop of GPU 1 does that score.
#   cd <run folder> && CUDA_VISIBLE_DEVICES=0 setsid -f nohup bash scores_gpu0_130k.sh >> logs/stops_gpu0.log 2>&1 < /dev/null
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
G=${CUDA_VISIBLE_DEVICES:?give the GPU in CUDA_VISIBLE_DEVICES}
source "$R/run.env"
source "$R/score.env"
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
K=130; DEADLINE=$(date -u -d '2026-12-25 20:40:00' +%s)
SHA=$(basename "$SCORE_CODE"); SHA=${SHA#code_}; SHA=${SHA:0:8}
log() { echo "$(date -u +%FT%TZ) stops (GPU $G): $*"; }
log "start (the split of the 130k scores: 8,192 and 1,024 on GPU $G, 32,768 on GPU 1), score code $SCORE_CODE"
[ -s "$R/heads/${K}k.done" ] || { log "no heads/${K}k.done, end"; exit 2; }
for spec in ts_c8192:720 ts_c1024:240; do
  label=${spec%%:*}; t80=${spec##*:}
  [ "$(cat "$R/eval/${K}k/${label}_$SHA/end" 2> /dev/null)" = ok ] && { log "${K}k $label: scored before"; continue; }
  grep -q "SCORE END ${K}k ts:" "$R/logs/stops_gpu1.log" && { log "${K}k $label: GATE: the 32,768 score on GPU 1 is at its end, the loop of GPU 1 does $label"; continue; }
  now=$(date +%s)
  [ $((now + 2 * t80)) -lt "$DEADLINE" ] || { log "${K}k $label: GATE: the time is not sufficient (2 x $t80 s), the loop of GPU 1 does $label"; continue; }
  log "SCORE START ${K}k $label"
  nohup setsid nvidia-smi -i "$G" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
    > "$R/logs/score${K}_${label}_gpu.csv" 2>&1 < /dev/null &
  smi=$!
  bash "$R/score_one.sh" "$K" "$label" >> "$R/logs/score_loop.log" 2>&1
  kill "$smi" 2> /dev/null
  peak=$(awk -F', ' '$3 ~ /^[0-9]+$/ {if ($3 + 0 > m) m = $3 + 0} END {print m + 0}' "$R/logs/score${K}_${label}_gpu.csv")
  log "SCORE END ${K}k $label: $(cat "$R/eval/${K}k/${label}_$SHA/end" 2> /dev/null) (peak GPU memory $peak MiB)"
done
log "end"
