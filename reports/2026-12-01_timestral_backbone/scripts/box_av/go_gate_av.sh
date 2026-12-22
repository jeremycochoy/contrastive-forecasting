#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): the gate of the trainer starts. It writes logs/GO_<run> for [F] and [F+Lrep] (start_av.sh
# waits for it) when all of these are true:
#   1. logs/READY_cf-513av (the check of the local copy);
#   2. the event CHECK 3 PASS of each run with the first batch from the local copy (check3_at_ready_av.sh: the line names the run with
#      no _hub and no _control suffix);
#   3. logs/START_F_ORDER: the runner writes it at the message "start [F]" of the orchestrator (the brief: "Do not start a trainer
#      before my message 'start [F]'").
# A CHECK 3 FAIL of a run with the local copy writes logs/NOGO_<run> (start_av.sh then ends with ABORT).
#   setsid -f nohup bash go_gate_av.sh >> logs/go_gate_av.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
R0=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
echo "$(date -u +%FT%TZ) go_gate: start"
while :; do
  ok=1
  [ -s "$L/READY_cf-513av" ] || ok=0
  [ -s "$L/START_F_ORDER" ] || ok=0
  for r in $R0 $R1; do
    if grep -q -E "CHECK 3 FAIL $r on " "$L/events.log" 2> /dev/null; then
      [ -e "$L/NOGO_$r" ] || { grep -E "CHECK 3 FAIL $r on " "$L/events.log" | tail -n 1 > "$L/NOGO_$r"; echo "$(date -u +%FT%TZ) go_gate: NOGO $r"; }
      ok=0
    fi
    grep -q -E "CHECK 3 PASS $r on " "$L/events.log" 2> /dev/null || ok=0
  done
  if [ "$ok" = 1 ]; then
    for r in $R0 $R1; do
      echo "$(date -u +%FT%TZ) GO: READY ($(cut -c1-20 "$L/READY_cf-513av")), check 1 PASS (args_check_av.txt), check 2 (the GPU tests) PASS, check 3 PASS with the local copy ($(grep -E "CHECK 3 PASS $r on " "$L/events.log" | tail -n 1 | cut -c1-20)), the order \"start [F]\" ($(head -n 1 "$L/START_F_ORDER" | cut -c1-120))" > "$L/GO_$r"
    done
    echo "$(date -u +%FT%TZ) go_gate: GO files written"; exit 0
  fi
  sleep 15
done
