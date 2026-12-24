#!/bin/bash
# Runs cold_check.py on a box next to its run, with gpu_peak_probe.py of the code (the peak of the process with
# the CUDA context, nvidia-smi per process). cf#513, run brief round 5.
#   bash cold_check_box.sh <code folder> <align|contrastive> <save> <out folder> [rows] [steps]
set -uo pipefail
CODE="${1:?}"; LOSS="${2:?}"; SAVE="${3:?}"; OUT="${4:?}"; ROWS="${5:-16}"; STEPS="${6:-6}"
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }
{
log "cold check: code $CODE, loss $LOSS, resume $SAVE, $ROWS rows, $STEPS steps, batch md5 $(md5sum < "$D/batch_256x4096.pt" | cut -c1-32)"
log "GPU before: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader); processes: $(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader | paste -sd' ')"
} >> "$OUT/cold_check.txt"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 "$D/cold_check.py" --code "$CODE" --loss "$LOSS" \
  --rows "$ROWS" --steps "$STEPS" --resume "$SAVE" --batch-file "$D/batch_256x4096.pt" --out "$OUT/saves" >> "$OUT/cold_check.txt" 2>&1 &
pid=$!
python3 "$CODE/scripts/gpu_peak_probe.py" --root-pid "$pid" --gpu 0 --interval 0.5 --out "$OUT/peak.json" > /dev/null 2>&1 &
probe=$!
wait "$pid"; rc=$?
wait "$probe"
log "exit code $rc; peak of the process (nvidia-smi, with the CUDA context): $(cat "$OUT/peak.json" 2> /dev/null)" >> "$OUT/cold_check.txt"
rm -f "$OUT"/saves/*.pth
