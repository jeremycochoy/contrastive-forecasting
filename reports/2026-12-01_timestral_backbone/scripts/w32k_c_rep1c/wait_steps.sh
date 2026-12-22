#!/bin/bash
# cf#513, 2026-12-20: waits until the losses CSV of the elisa trainer has N+1 lines (N steps), or the trainer process ends,
# or an EMERGENCY save, or MAX seconds pass. It prints one line and ends.
#   bash wait_steps.sh <N> [MAX=7200]
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
RUN=$(basename "$D"); CSV=$D/checkpoints/${RUN}_losses.csv; N=$1; MAX=${2:-7200}; end=$(( $(date +%s) + MAX ))
while [ "$(date +%s)" -lt "$end" ]; do
  n=$(( $(wc -l < "$CSV" 2> /dev/null || echo 1) - 1 ))
  [ "$n" -ge "$N" ] && { echo "$(date -u +%FT%TZ) STEPS $n reached"; exit 0; }
  pid=$(cat "$D/trainer.pid" 2> /dev/null)
  [ -n "$pid" ] && ! kill -0 "$pid" 2> /dev/null && { echo "$(date -u +%FT%TZ) TRAINER ENDED (pid $pid) at $n steps: $(tail -n 2 "$D/logs/train.log" | tr '\n' ' ' | cut -c1-300)"; exit 1; }
  ls "$D"/checkpoints/*EMERGENCY* > /dev/null 2>&1 && { echo "$(date -u +%FT%TZ) EMERGENCY save at $n steps"; exit 1; }
  sleep 20
done
echo "$(date -u +%FT%TZ) TIMEOUT after $MAX s at $n steps: $(grep -E '^\[' "$D/logs/train.log" | tail -n 1)"
