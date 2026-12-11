#!/bin/bash
# One speed sample of the resumed run on cf-513n (cf#513): the box download over 60 s (the bytes of the network
# interfaces), the mean GPU use of 60 samples 1 s apart, the GPU memory, and the last step and steps/s of train.log.
#   bash speed_sample.sh >> logs/speed_first10min_cf-513n_<run>.log
RUN=timestral_w4096_tau25_cw20_matched_norep_dk025
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
out=$(timeout 150 ssh -p 41169 $O root@207.32.164.220 "RUN=$RUN bash -s" <<'EOS'
rx() { cat /sys/class/net/*/statistics/rx_bytes | awk '{s += $1} END {printf "%.0f", s}'; }
a=$(rx); g=0
for i in $(seq 1 60); do g=$((g + $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits))); sleep 1; done
b=$(rx)
t=$(grep -E '^\[ *[0-9]+\]' /workspace/cf513/$RUN/logs/train.log | tail -n 1 | sed -E 's/^\[ *([0-9]+)\] .* ([0-9.]+) steps\/s.*/\1 \2/')
echo $(( (b - a) / 60 )) $(( g / 60 )) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $t
EOS
)
read -r bps gpu mem step sps <<< "$out"
echo "$(date -u +%FT%TZ) cf-513n $RUN (resumed 11:00:18 UTC from the 50k pair): box download $(python3 -c "print('%.1f' % ($bps / 1e6))") MB/s over 60 s, mean GPU use $gpu %, GPU memory $mem MiB, step $step, $sps steps/s (log)"
