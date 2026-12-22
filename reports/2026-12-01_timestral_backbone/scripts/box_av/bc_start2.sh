#!/bin/bash
# cf#513, 2026-12-22 (the order of the orchestrator of about 22:40 UTC): row 10 (_ab10_dropout01) again from step 0 on cf-513bc with the code df669ea0: wait for setup_bc.sh,
# then logs/GO_<row 6>, start_bc.sh <row 6> 0 with SKIP_READY=1 (the Hub stream: no local copy on a disk of 60 GB), then at its event
# TRAINER START the watch of the stop rule (watch_bc.sh) and the end copy (end_copy_bc.sh).
#   setsid -f nohup bash bc_start2.sh >> logs/bc_start2.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01
until grep -q "setup_bc: end" "$L/setup_bc.log" 2> /dev/null; do
  grep -q "setup_bc: FAIL" "$L/setup_bc.log" 2> /dev/null && { echo "$(date -u +%FT%TZ) ROW START HOLD 10 on cf-513bc: setup_bc.sh failed" >> "$L/events.log"; exit 2; }
  sleep 20
done
echo "$(date -u +%FT%TZ) GO: the order of the orchestrator (20:40 UTC): row 10 again from step 0 on cf-513bc GPU 0 with the code df669ea0 (the fused attention kernel with dropout, torch.compile on), the Hub stream; args_check_ab10_df.py PASS (dropout, run_name, data_root; compile true)" > "$L/GO_$A6"
SKIP_READY=1 bash "$W/start_bc.sh" "$A6" 0 >> "$L/start_$A6.log" 2>&1 &
st=$!
until grep -q "TRAINER START $A6 " "$L/events.log" 2> /dev/null; do kill -0 $st 2> /dev/null || { echo "$(date -u +%FT%TZ) bc_start2: start_bc.sh ended before TRAINER START"; exit 2; }; sleep 30; done
cd "$W" && RUNS="$A6" setsid -f nohup bash watch_bc.sh >> "$L/watch_bc.log" 2>&1 < /dev/null
setsid -f nohup bash "$W/end_copy_bc.sh" "$A6" >> "$L/end_copy_$A6.log" 2>&1 < /dev/null
echo "$(date -u +%FT%TZ) bc_start2: watch_bc.sh and end_copy_bc.sh started"
wait $st
echo "$(date -u +%FT%TZ) bc_start2: end"
