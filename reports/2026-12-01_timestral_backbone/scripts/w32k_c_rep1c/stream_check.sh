#!/bin/bash
# Runs stream_check.py with the Hub token of run.env (never printed).
#   bash stream_check.sh > logs/stream_check.txt 2>&1
source /home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k/run.env
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [ -s "${HF_TOKEN_FILE:-/nonexistent}" ]; then HF_TOKEN=$(cat "$HF_TOKEN_FILE"); export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"; fi
echo "$(date -u +%FT%TZ) stream_check: link $(cat /sys/class/net/enp37s0f1/speed) Mb/s, ingress shaper: $(tc qdisc show dev ifb4enp37s0f1 2>/dev/null | grep -o 'bandwidth [^ ]*')"
CUDA_VISIBLE_DEVICES= python3 /home/jupyter/cf_runs/cf-513/w32k_c_rep1c/stream_check.py "$CODE"
