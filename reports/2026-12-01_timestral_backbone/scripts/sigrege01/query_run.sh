#!/bin/bash
# The box side of wait_run.sh (cf#513): one line for each fact of the run <run> (query_sigrege01_v2.sh with the run name
# as an argument).
#   bash /workspace/cf513/query_run.sh <run>
RUN="${1:?}"
cd /workspace/cf513/$RUN || exit 3
t=$(grep -E '^\[ *[0-9]+\]' logs/train.log | tail -n 1 | sed -E 's/^\[ *([0-9]+)\] loss=([^ ]+) .* ([0-9.]+) steps\/s.*/\1 \2 \3/')
echo "train ${t:-0 - 0}"
pid=$(cat trainer.pid 2>/dev/null); kill -0 "$pid" 2>/dev/null && echo "alive 1" || echo "alive 0"
echo "stop $([ -e stop ] && echo 1 || echo 0)"
echo "starts $(grep -c 'supervise: start ' logs/supervise.log)"
echo "emergency $(ls checkpoints/ | grep -c EMERGENCY)"
echo "failed $(cat logs/follow_heads.log logs/score_loop.log 2>/dev/null | grep -c FAILED)"
echo "tb $(grep -c Traceback logs/train.log)"
s=""; for k in 10 20 25 40 50 60 75 80 100 120 125 150 160 166 240 320; do
  ls checkpoints/ | grep -q -E "^${RUN}(_r[0-9]+)?_${k}k_optimizer[.]pth$" && s="$s $k"
done; echo "saves${s:- }"
echo "heads $(ls heads/ 2>/dev/null | grep -E '^[0-9]+k[.]done$' | sed 's/k.done//' | sort -n | paste -sd' ')"
echo "scores $(ls results/ 2>/dev/null | grep -E '^score_.*[.]txt$' | sed -E "s/^score_${RUN}(_r[0-9]+)?_([0-9]+)k_(.*)_[0-9a-f]{8}[.]txt$/\2:\3/" | sort -n | paste -sd' ')"
echo "gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
f=$(ls -t logs/head_*.log 2>/dev/null | head -n 1)
[ -n "$f" ] && echo "headstep $(basename "$f" .log) $(grep -E '^\[ *[0-9]+\]' "$f" | tail -n 1 | grep -o -E '^\[ *[0-9]+\]' | tr -d '[] ')" || echo "headstep none"
# v2 (2026-12-04, the link rule of the orchestrator): the received bytes of the network interfaces, the time, and the
# mean GPU use of 5 samples 1 s apart.
echo "rx $(cat /sys/class/net/*/statistics/rx_bytes 2>/dev/null | paste -sd+ | python3 -c 'import sys; print(eval(sys.stdin.read() or "0"))') $(date +%s)"
echo "gpumean $(for i in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 1; done | awk '{s+=$1} END {printf "%.0f", s/NR}')"
