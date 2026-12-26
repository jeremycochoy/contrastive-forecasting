#!/bin/bash
# cf#513, 2026-12-22 (the change of plan of the orchestrator of 20:40 UTC): row 6 (_ab06_gru) on cf-513bb: wait for the end of setup_bb.sh,
# then logs/GO_<row 6>, start_bb.sh <row 6> 0 with SKIP_READY=1 (the Hub stream: no local copy on a disk of 60 GB), then at its event
# TRAINER START the watch of the stop rule (watch_bb.sh) and the end copy (end_copy_bb.sh).
#   setsid -f nohup bash bb_start.sh >> logs/bb_start.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
until grep -q "setup_bb: end" "$L/setup_bb.log" 2> /dev/null; do
  grep -q "setup_bb: FAIL" "$L/setup_bb.log" 2> /dev/null && { echo "$(date -u +%FT%TZ) ROW START HOLD 06 on cf-513bb: setup_bb.sh failed" >> "$L/events.log"; exit 2; }
  sleep 20
done
echo "$(date -u +%FT%TZ) GO: the order of the orchestrator (20:40 UTC): row 6 on cf-513bb GPU 0, the Hub stream; args_check_ab_av.py PASS (patch_embedding, run_name, data_root), the smoke test PASS (cf-513av GPU 2)" > "$L/GO_$A6"
SKIP_READY=1 bash "$W/start_bb.sh" "$A6" 0 >> "$L/start_$A6.log" 2>&1 &
st=$!
until grep -q "TRAINER START $A6 " "$L/events.log" 2> /dev/null; do kill -0 $st 2> /dev/null || { echo "$(date -u +%FT%TZ) bb_start: start_bb.sh ended before TRAINER START"; exit 2; }; sleep 30; done
cd "$W" && RUNS="$A6" setsid -f nohup bash watch_bb.sh >> "$L/watch_bb.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/end_copy_bb.sh" "$A6" >> "$L/end_copy_$A6.log" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) bb_start: watch_bb.sh and end_copy_bb.sh started"
wait $st
echo "$(date -u +%FT%TZ) bb_start: end"
