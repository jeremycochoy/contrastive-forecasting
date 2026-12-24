#!/bin/bash
# cf#513, 2026-12-21: net_sampler.sh of w32k_c_rep1c for a small run (TAG S64 or S128). Each 10 s: unix time, rchar of the
# trainer process (/proc/<pid>/io: the bytes of its read calls, thus of its Hub reads), rx_bytes of the interface of the
# default route of elisa (all processes; enp37s0f0 since 2026-12-21 11:38 UTC), the line count of the losses CSV. To
# logs/net.tsv of the run folder, until MAX s pass or the trainer process ends. It waits up to 10 min for trainer.pid.
#   setsid -f nohup bash net_sampler_small.sh <TAG> [MAX=400000] > /dev/null 2>&1 < /dev/null
TAG=$1; source /home/jupyter/cf_runs/cf-513/w32k_small/small_env.sh || exit 2
CSV=$D/checkpoints/${RUN}_losses.csv; end=$(( $(date +%s) + ${2:-400000} ))
for _ in $(seq 60); do [ -s "$D/trainer.pid" ] && break; sleep 10; done
pid=$(cat "$D/trainer.pid" 2> /dev/null) || exit 2
dev=$(ip route show default | awk '{print $5; exit}')
echo "# net_sampler_small ($TAG): trainer $pid, interface $dev" >> "$D/logs/net.tsv"
while [ "$(date +%s)" -lt "$end" ] && kill -0 "$pid" 2> /dev/null; do
  echo "$(date +%s) $(awk '/^rchar/{print $2}' /proc/$pid/io) $(cat /sys/class/net/$dev/statistics/rx_bytes) $(wc -l < "$CSV" 2> /dev/null || echo 0)" >> "$D/logs/net.tsv"
  sleep 10
done
