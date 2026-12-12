#!/bin/bash
# One speed sample of a run of cf#513 on its box: the box download over 60 s (the bytes of the network
# interfaces), the mean GPU use of 60 samples 1 s apart, the GPU memory, and the last step and steps/s of train.log.
#   RUN=<run> BOX=root@<ip> PORT=<port> LABEL=<label> NOTE="<start>" bash speed_sample.sh >> <log>
RUN="${RUN:?}"; BOX="${BOX:?}"; PORT="${PORT:?}"; LABEL="${LABEL:?}"; NOTE="${NOTE:-}"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
out=$(timeout 150 ssh -p $PORT $O $BOX "RUN=$RUN bash -s" <<'EOS'
rx() { cat /sys/class/net/*/statistics/rx_bytes | awk '{s += $1} END {printf "%.0f", s}'; }
a=$(rx); g=0
for i in $(seq 1 60); do g=$((g + $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits))); sleep 1; done
b=$(rx)
t=$(grep -E '^\[ *[0-9]+\]' /workspace/cf513/$RUN/logs/train.log | tail -n 1 | sed -E 's/^\[ *([0-9]+)\] .* ([0-9.]+) steps\/s.*/\1 \2/')
echo $(( (b - a) / 60 )) $(( g / 60 )) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $t
EOS
)
read -r bps gpu mem step sps <<< "$out"
echo "$(date -u +%FT%TZ) $LABEL $RUN ($NOTE): box download $(python3 -c "print('%.1f' % ($bps / 1e6))") MB/s over 60 s, mean GPU use $gpu %, GPU memory $mem MiB, step $step, $sps steps/s (log)"
