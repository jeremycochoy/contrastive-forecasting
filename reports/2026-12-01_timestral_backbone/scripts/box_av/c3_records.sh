#!/bin/bash
# cf#513, 2026-12-24: the stop records of blue seed 3 (_abC0_seed3). Its scores come in 2 parts from different boxes (ts, then ts_c8192
# with ts_c1024), so no single STOP COMPLETE line holds the 3 scores. For each stop (80k, 40k, 20k, 10k): when elisa has the 98-line
# results file of each label, eval_to_s3_av.py (the score folders to S3) and stop_commit_av.sh c0s3 <k> f2c21236 <box of the head>,
# then the event C3 STOP RECORD <k>k with the commit and the 3 scores. The end at the 4 records.
#   setsid -f nohup bash c3_records.sh >> logs/c3_records.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; PY=/home/jupyter/rnd/.venv/bin/python3
C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
declare -A BOX=([80]=cf-513bj [40]=cf-513bg [20]=cf-513bg [10]=cf-513bj) DONE=()
log() { echo "$(date -u +%FT%TZ) c3_records: $*"; }
complete() {  # k: 0 when elisa has the 3 results files of 98 lines
  local c
  for c in ts ts_c8192 ts_c1024; do
    [ "$(wc -l < "$CF/$C3/eval/${1}k/${c}_f2c21236/gift_eval_results/all_results.csv" 2> /dev/null || echo 0)" = 98 ] || return 1
  done
}
log "start"
while [ "${#DONE[@]}" -lt 4 ]; do
  for k in 80 40 20 10; do
    [ -n "${DONE[$k]:-}" ] && continue
    complete "$k" || continue
    sleep 60   # the puller writes the summary after the results file
    timeout 600 "$PY" "$W/eval_to_s3_av.py" "$C3:$k" > "$L/eval_to_s3_c3_${k}k.log" 2>&1
    out=$(cd "$W" && timeout 900 bash stop_commit_av.sh c0s3 "$k" f2c21236 "${BOX[$k]}" 2>&1)
    echo "$out" > "$L/stop_commit_c3_${k}k.log"
    sha=$(grep -o -E '^[0-9a-f]{8} ' <<< "$out" | tail -n 1 | tr -d ' ')
    sc=$(grep -E '^SCORES ' <<< "$out" | tail -n 1 | sed 's/^SCORES c0s3 //')
    echo "$(date -u +%FT%TZ) C3 STOP RECORD ${k}k: commit ${sha:-none}; ${sc:-no scores line}; S3: $(tail -n 1 "$L/eval_to_s3_c3_${k}k.log" | sed "s/$C3/seed 3/" | cut -c1-80)" >> "$L/events.log"
    log "${k}k: commit ${sha:-none}"
    DONE[$k]=1
  done
  sleep 60
done
log "end"
