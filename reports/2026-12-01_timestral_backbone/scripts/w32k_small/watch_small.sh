#!/bin/bash
# cf#513, 2026-12-21 (run_small_elisa_brief.md): the waiter of the 2 small sphere runs between 2 heartbeats (watch_run.sh and
# watch_heads.sh of w32k_c_rep1c for both run folders). It ends at the first event, or after MAX s (the heartbeat).
# The events of each run: a new numbered save, an EMERGENCY save, a line "OutOfMemoryError" in train.log, a new file stop,
# no trainer process for 3 min while the run has no file stop, a new line "EVENT" or "exit code" of its elisa_jobs.log, a
# new line "OutOfMemoryError" or "Traceback" in a head log, a new line "SCORE FAILED", the end of its elisa_jobs.sh, a
# failed pass of its S3 loop. Also less than 8 GB free on /home. At the end it prints the event and status_small.sh.
#   bash watch_small.sh [MAX=3600]
W=/home/jupyter/cf_runs/cf-513/w32k_small; CF=/home/jupyter/cf_runs/cf-513
# The sphere runs (S64S, S128S) since 2026-12-21 14:00 UTC: the no-sphere S64 stopped, and the no-sphere S128 never ran.
TAGS=(S64S S128S)
declare -A DIR=([S64S]=$CF/elisa_train/timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
                [S128S]=$CF/elisa_train/timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k)
MAX=${1:-3600}; end=$(( $(date +%s) + MAX ))
cnt() { local n; n=$(cat "${@:2}" 2> /dev/null | grep -c -E "$1"); echo "${n:-0}"; }
saves() { ls "$1"/checkpoints/ 2> /dev/null | grep -c -E "_[0-9]+k_optimizer\.pth$"; }
jobs_pid() { local p; for p in $(pgrep -f "bash elisa_jobs.sh"); do [ "$(readlink /proc/$p/cwd)" = "$1" ] && echo "$p"; done; }
key() {  # the counters of one run, in one line
  local d=$1 t=$2
  echo "$(saves "$d") $(ls "$d"/checkpoints/*EMERGENCY* 2> /dev/null | wc -l) $(cnt OutOfMemoryError "$d/logs/train.log") \
$([ -e "$d/stop" ] && echo 1 || echo 0) $(cnt EVENT "$d/logs/elisa_jobs.log") $(cnt "exit code" "$d/logs/elisa_jobs.log") \
$(cnt "OutOfMemoryError|Traceback" "$d"/logs/head_*k.log) $(cnt "SCORE FAILED" "$d/logs/score_loop.log") \
$(cnt "the pass failed|FAILED:" "$W/logs/s3_loop_$t.log") $([ -n "$(jobs_pid "$d")" ] && echo 1 || echo 0)"
}
NAMES=(saves EMERGENCY trainer_OOM stop_file job_EVENT head_try_end head_error score_failed s3_failed jobs_alive)
declare -A K0 DEAD
for t in "${TAGS[@]}"; do K0[$t]=$(key "${DIR[$t]}" "$t"); DEAD[$t]=0; done
event="heartbeat after $MAX s"
while [ "$(date +%s)" -lt "$end" ]; do
  for t in "${TAGS[@]}"; do
    d=${DIR[$t]}; k=$(key "$d" "$t")
    if [ "$k" != "${K0[$t]}" ]; then
      read -r -a a <<< "${K0[$t]}"; read -r -a b <<< "$k"; what=""
      for i in "${!NAMES[@]}"; do [ "${a[$i]}" != "${b[$i]}" ] && what="$what ${NAMES[$i]} ${a[$i]}->${b[$i]}"; done
      event="$t:$what"
      case $what in *job_EVENT*) event="$event: $(grep EVENT "$d/logs/elisa_jobs.log" | tail -n 1 | cut -c1-200)";; esac
      case $what in *head_try_end*) event="$event: $(grep "exit code" "$d/logs/elisa_jobs.log" | tail -n 1 | cut -c1-160)";; esac
      case $what in *saves*) sleep 40;; esac
      break 2
    fi
    p=$(cat "$d/trainer.pid" 2> /dev/null)
    if [ -n "$p" ] && [ ! -e "$d/stop" ]; then
      if kill -0 "$p" 2> /dev/null; then DEAD[$t]=0; else DEAD[$t]=$(( DEAD[$t] + 1 )); fi
      [ "${DEAD[$t]}" -ge 6 ] && { event="$t: NO TRAINER PROCESS for 3 min: $(tail -n 2 "$d/logs/supervise.log" | tr '\n' ' ')"; break 2; }
    fi
  done
  [ "$(df --output=avail -B1G /home | tail -n 1 | tr -d ' ')" -lt 8 ] && { event="LOW DISK: $(df -h /home | awk 'NR==2{print $4}') free"; break; }
  sleep 30
done
echo "EVENT: $event"
for t in "${TAGS[@]}"; do [ -e "${DIR[$t]}/trainer.pid" ] && bash "$W/status_small.sh" "$t"; done
true
