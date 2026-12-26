#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the waiter of the runner (wait_ev_av.sh of runner/box_av for cf-513bk). It waits for a
# key line in logs/events.log after the line N (the last line that the runner handled), prints the new lines and ends; or it ends after MAX
# s (default 3600) with a status line. Start it from the last handled line, not from wc -l after the work (memory event-log-waiter-race).
#   bash wait_ev_bk.sh <N> [MAX]
L=/home/jupyter/cf_runs/cf-513/runner/box_bk/logs; E=$L/events.log; N=${1:?}; MAX=${2:-3600}; t0=$(date +%s)
KEY='TRAINER START|ABORT|OOM|FIRST SAVE|FIRST BATCH DIFFERS|ALARM|STOP RULE|EMERGENCY|trainer ended|supervise.sh start|TRAINER SLOW|SCORE END|BM READY|HEAD START|HEAD RATE|HEAD END|HEAD FAILED|SCORE FAILED|STOP COMPLETE|MEANS|DISK UNDER|CREDIT UNDER|DATA WAIT|FIRST SCORE PEAK|RUN END IN S3|FAIL'
while :; do
  n=$(wc -l < "$E")
  if [ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | grep -q -E "$KEY"; then sleep 5; break; fi
  [ $(( $(date +%s) - t0 )) -ge "$MAX" ] && break
  sleep 20
done
n=$(wc -l < "$E")
echo "events.log lines $N -> $n"
[ "$n" -gt "$N" ] && tail -n +"$((N + 1))" "$E" | sed -E 's/timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k/[L9-Fixed]/g' | cut -c1-700
tail -n 1 "$L/stop_watch_bm.log" | cut -c1-300
