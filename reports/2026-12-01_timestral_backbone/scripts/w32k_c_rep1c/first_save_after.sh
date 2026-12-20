#!/bin/bash
# cf#513, 2026-12-20: waits for the 1k save of the elisa trainer (the backbone and its optimizer file, both whole), then runs
# first_save_check.py on the CPU (each AdamW state finite, forecast_query moves from 0) into logs/first_save_check.txt.
#   setsid -f nohup bash first_save_after.sh >> logs/first_save_after.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/w32k_c_rep1c
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
RUN=$(basename "$D"); B=$D/checkpoints/${RUN}_1k.pth; O=$D/checkpoints/${RUN}_1k_optimizer.pth
source "$D/run.env"
echo "$(date -u +%FT%TZ) first_save_after: wait for $(basename "$B") and its optimizer file"
until [ -s "$O" ] && [ $(( $(date +%s) - $(stat -c %Y "$O") )) -ge 30 ]; do sleep 30; done
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 10 python3 "$W/first_save_check.py" "$CODE" "$B" "$O" -- $FLAGS > "$W/logs/first_save_check.txt" 2>&1
echo "$(date -u +%FT%TZ) first_save_after: exit code $?: $(tail -n 1 "$W/logs/first_save_check.txt")"
