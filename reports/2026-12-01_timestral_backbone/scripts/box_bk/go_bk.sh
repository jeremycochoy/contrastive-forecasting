#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the launcher of [L9-Fixed] on cf-513bk (box_start.sh of runner/box_av for this box). It
# writes logs/GO_<run> (the checks 1 to 3 of the brief passed), runs start_bk.sh <run> 0 with SKIP_READY=1 (the Hub stream), then at its
# event TRAINER START: the watch of the stop rule (watch_bk.sh), the end copy at 130k (end_copy_bk130.sh) and, on the box, the stops of
# GPU 1 (stops_gpu1_bk.sh: the heads and the 3 scores of 10k, 20k, 40k, one job at a time).
#   setsid -f nohup bash go_bk.sh "<GO text>" >> logs/go_bk.log 2>&1 < /dev/null
GO=${1:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k
B=root@122.117.118.68; P=39007
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) go_bk: $*"; }
echo "$(date -u +%FT%TZ) GO: $GO" > "$L/GO_$RUN"
SKIP_READY=1 bash "$W/start_bk.sh" "$RUN" 0 >> "$L/start_$RUN.log" 2>&1 &
st=$!
until grep -q "TRAINER START $RUN " "$L/events.log" 2> /dev/null; do kill -0 $st 2> /dev/null || { log "start_bk.sh ended before TRAINER START"; exit 2; }; sleep 30; done
cd "$W" && RUNS="$RUN" setsid -f nohup bash watch_bk.sh >> "$L/watch_bk.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/end_copy_bk130.sh" "$RUN" >> "$L/end_copy_$RUN.log" 2>&1 < /dev/null
timeout 60 ssh -n $O -p $P $B "cd $H/$RUN && CUDA_VISIBLE_DEVICES=1 setsid -f nohup bash stops_gpu1_bk.sh >> logs/stops_gpu1.log 2>&1 < /dev/null; sleep 2; pgrep -f '^bash stops_gpu1_bk[.]sh' | paste -sd' '" > "$L/stops_gpu1_pid.txt"
log "watch_bk.sh, end_copy_bk130.sh and stops_gpu1_bk.sh (box PID $(cat "$L/stops_gpu1_pid.txt")) started"
wait $st
log "end"
