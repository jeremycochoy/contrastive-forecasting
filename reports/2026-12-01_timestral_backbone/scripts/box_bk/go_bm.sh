#!/bin/bash
# cf#513, 2026-12-25: the launcher of the jobs of cf-513bm after the move of the trainer (resume_bm.sh). At the event RESUME START: the watch of
# the stop rule (watch_bm.sh), the end copy at 130k (end_copy_bm130.sh), the watch of the events (stop_watch_bm.sh), the 3 scores of 20k and
# 40k on GPU 1 of cf-513bm (scores_gpu1_bk.sh "20 40"); then the jobs of cf-513bk that wait for 130k stop (by PID, after a check of the
# command line): stop_at.sh of the box (STOP_K 130) and end_copy_bk130.sh on elisa. At RESUME ABORT: no start.
#   setsid -f nohup bash go_bm.sh <N> >> logs/go_bm.log 2>&1 < /dev/null      (N: the last handled line of logs/events.log)
N=${1:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; R=$H/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) go_bm: $*"; }
until line=$(tail -n +"$((N + 1))" "$L/events.log" | grep -m 1 -E "RESUME (START|ABORT) $RUN"); [ -n "$line" ]; do sleep 20; done
log "$line"
grep -q "RESUME ABORT" <<< "$line" && { log "no start"; exit 2; }
cd "$W" && RUNS="$RUN" setsid -f nohup bash watch_bm.sh >> "$L/watch_bm.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/end_copy_bm130.sh" "$RUN" >> "$L/end_copy_bm_$RUN.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/stop_watch_bm.sh" >> "$L/stop_watch_bm.log" 2>&1 < /dev/null
timeout 60 ssh -n $O -p 46920 root@199.126.134.31 "cd $R && CUDA_VISIBLE_DEVICES=1 setsid -f nohup bash scores_gpu1_bk.sh '20 40' >> logs/stops_gpu1.log 2>&1 < /dev/null; sleep 2; pgrep -f '^bash scores_gpu1_bk[.]sh' | paste -sd' '" > "$L/scores_gpu1_bm_pid.txt"
log "watch_bm.sh, end_copy_bm130.sh, stop_watch_bm.sh and scores_gpu1_bk.sh '20 40' on cf-513bm (PID $(cat "$L/scores_gpu1_bm_pid.txt")) started"
timeout 60 ssh -n $O -p 39007 root@122.117.118.68 "for p in \$(pgrep -f '^bash stop_at[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && ! tr '\\0' '\\n' < /proc/\$p/environ | grep -q '^STOP_K=' && { echo \"stop_at.sh \$p (STOP_K 130) of cf-513bk: SIGTERM\"; kill -TERM \$p; }; done"
for p in $(pgrep -f "end_copy_bk130[.]sh $RUN"); do
  [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] && { log "end_copy_bk130.sh $p: SIGTERM"; kill -TERM "$p"; }
done
log "end"
