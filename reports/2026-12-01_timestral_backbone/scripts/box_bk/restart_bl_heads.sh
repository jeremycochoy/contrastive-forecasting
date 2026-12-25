#!/bin/bash
# cf#513, 2026-12-25: the start of the heads of cf-513bl after its second GPU test run (the first run: test_kernels.py did not import
# gift_eval). It waits for the event GPU TESTS of cf-513bl after line N of logs/events.log. With each pytest exit code 0: it deletes
# /tmp/pytest-of-root on cf-513bl (test_mup.py leaves about 4.8 GB there, the disk has 19 GB), then starts heads_bl.sh on cf-513bl and
# relay_bl.sh on elisa. Else an event HEAD HOLD.
#   setsid -f nohup bash restart_bl_heads.sh <N> >> logs/restart_bl_heads.log 2>&1 < /dev/null
N=${1:?}; W=/home/jupyter/cf_runs/cf-513/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
log() { echo "$(date -u +%FT%TZ) restart_bl_heads: $*"; }
until line=$(tail -n +"$((N + 1))" "$L/events.log" | grep -m 1 "GPU TESTS 756450d0 on cf-513bl"); [ -n "$line" ]; do sleep 20; done
log "$line"
if grep -q -E "rc [1-9]" <<< "$line" || ! grep -q "test_kernels.py: [0-9]* passed" <<< "$line"; then
  echo "$(date -u +%FT%TZ) HEAD HOLD $RUN on cf-513bl: the second GPU test run did not pass: ${line#* GPU TESTS }" >> "$L/events.log"; exit 2
fi
timeout 120 ssh -n $O -p 40087 root@131.226.219.15 "rm -rf /tmp/pytest-of-root; df -h / | tail -n 1; cd $H/$RUN && setsid -f nohup bash heads_bl.sh >> logs/heads_bl.log 2>&1 < /dev/null; sleep 2; pgrep -f '^bash heads_bl[.]sh' | paste -sd' '"
cd "$W" && STOPS="10 20 40" setsid -f nohup bash relay_bl.sh >> "$L/relay_bl.log" 2>&1 < /dev/null
log "heads_bl.sh and relay_bl.sh started"
