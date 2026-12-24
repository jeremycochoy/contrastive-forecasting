#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): GPU 0 of cf-513au back to all jobs when the [S128] trainer ends. Each 30 s it reads
# supervise.log of the run folder on the box. At "stop file, end" (stop_at.sh after the 80k save), an EMERGENCY save or the end of the
# starts, and when nvidia-smi of GPU 0 lists no trainer PID, it removes logs/SCORES_ONLY_gpu0 (the dispatcher then gives GPU 0 heads
# and scores) and writes an event line.
#   setsid -f nohup bash free_gpu0_au.sh >> logs/free_gpu0_au.log 2>&1 < /dev/null
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_au; L=$W/logs; B=root@159.48.242.3; P=51656
R=/workspace/cf513/timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xa() { timeout 60 ssh -n $O -p "$P" "$B" "$@"; }
echo "$(date -u +%FT%TZ) free_gpu0_au: start"
until [ "$(xa "grep -c -E 'stop file, end|EMERGENCY save|starts used, end' $R/logs/supervise.log 2> /dev/null")" -ge 1 ] 2> /dev/null; do sleep 30; done
pid=$(xa "cat $R/trainer.pid 2> /dev/null")
for i in $(seq 1 20); do
  [ -n "$pid" ] && xa "nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -q -x '$pid'" || break
  sleep 15
done
rm -f "$L/SCORES_ONLY_gpu0"
echo "$(date -u +%FT%TZ) GPU 0 FREE cf-513au: the [S128] trainer ended ($(xa "tail -n 2 $R/logs/supervise.log" | paste -sd'|' | cut -c1-200)); logs/SCORES_ONLY_gpu0 removed: GPU 0 takes heads and scores" >> "$L/events.log"
echo "$(date -u +%FT%TZ) free_gpu0_au: end"
