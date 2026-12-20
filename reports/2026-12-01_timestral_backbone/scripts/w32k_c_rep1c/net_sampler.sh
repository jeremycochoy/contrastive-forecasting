#!/bin/bash
# cf#513, 2026-12-20: the read rate of the elisa trainer. Each 10 s: unix time, rchar of the trainer process (/proc/<pid>/io:
# the bytes of its read calls, thus of its Hub reads), rx_bytes of the elisa link enp37s0f1 (all processes), the line count
# of the losses CSV. To logs/net.tsv of the run folder, until MAX s pass or the trainer process ends.
#   setsid -f nohup bash net_sampler.sh [MAX=10800] > /dev/null 2>&1 < /dev/null
D=/home/jupyter/cf_runs/cf-513/elisa_train/timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
RUN=$(basename "$D"); CSV=$D/checkpoints/${RUN}_losses.csv; end=$(( $(date +%s) + ${1:-10800} ))
pid=$(cat "$D/trainer.pid")
while [ "$(date +%s)" -lt "$end" ] && kill -0 "$pid" 2> /dev/null; do
  echo "$(date +%s) $(awk '/^rchar/{print $2}' /proc/$pid/io) $(cat /sys/class/net/enp37s0f1/statistics/rx_bytes) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> "$D/logs/net.tsv"
  sleep 10
done
