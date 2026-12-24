#!/bin/bash
# cf#513, 2026-12-22 (run_box_av_f_brief.md): at READY (the check of the local copy), check 3 again for [F] on GPU 0 and [F+Lrep] on
# GPU 1 (the GPUs of their trainers), with the first batch from the local copy (check3_av.sh with no HUB). The 2 checks run at the same
# time; each writes its event line CHECK 3 PASS or CHECK 3 FAIL.
#   setsid -f nohup bash check3_at_ready_av.sh >> logs/check3_at_ready_av.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/runner/box_av; L=$W/logs
R0=timestral_w32768_d512h8_align_cov_rep0_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
echo "$(date -u +%FT%TZ) check3_at_ready: wait for READY_cf-513av"
until [ -s "$L/READY_cf-513av" ]; do grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && { echo "COPY CHECK FAIL: no check"; exit 2; }; sleep 20; done
echo "$(date -u +%FT%TZ) check3_at_ready: READY; check 3 for both runs with the local copy"
bash "$W/check3_av.sh" "$R0" 0 >> "$L/check3_av.log" 2>&1 &
bash "$W/check3_av.sh" "$R1" 1 >> "$L/check3_av.log" 2>&1 &
wait
echo "$(date -u +%FT%TZ) check3_at_ready: end"
