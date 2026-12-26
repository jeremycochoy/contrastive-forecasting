#!/bin/bash
# cf#513, 2026-12-24 (the order of the orchestrator of about 23:10 UTC: "Measure the data wait of the trainer before and during the 10k head.
# If the trainer data wait goes above 10%, tell me at once with the 2 rates"): one window of SECONDS (default 600) on cf-513bk. nvidia-smi
# samples GPU 0 (the trainer) each second; the data wait is 100 % minus the mean GPU use (the measure of first_steps.py). The trainer rate:
# the rows of its losses CSV at the start and at the end of the window. With a head on GPU 1, also its rate (its CSV rows) and the GPU 1 use.
# One event line "DATA WAIT <label>: ..."; with the label "during" and a data wait above 10 %, also "DATA WAIT ALARM".
#   setsid -f nohup bash data_wait_bk.sh <before|during> [SECONDS] >> logs/data_wait_bk.log 2>&1 < /dev/null
set -uo pipefail
LB=${1:?}; S=${2:-600}
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; R=$H/$RUN
B=root@122.117.118.68; P=39007
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
out=$(timeout $(( S + 120 )) ssh -n $O -p "$P" "$B" "
cd $R || exit 2
csv=\$(ls -t checkpoints/${RUN}*_losses.csv | head -n 1); hcsv=\$(ls -t heads/checkpoints/*_losses.csv 2> /dev/null | head -n 1)
a=\$(wc -l < \$csv); ha=\$( [ -n \"\$hcsv\" ] && wc -l < \$hcsv || echo 0); t0=\$(date +%s)
timeout $S nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > /tmp/data_wait_$LB.csv 2>&1
b=\$(wc -l < \$csv); hb=\$( [ -n \"\$hcsv\" ] && wc -l < \$hcsv || echo 0); t1=\$(date +%s)
awk -F', ' -v a=\$a -v b=\$b -v ha=\$ha -v hb=\$hb -v dt=\$((t1 - t0)) -v h=\"\$hcsv\" '
  \$1 == 0 {n0++; u0 += \$2; if (\$3 > m0) m0 = \$3} \$1 == 1 {n1++; u1 += \$2; if (\$3 > m1) m1 = \$3}
  END {printf \"trainer %.2f steps/s (CSV rows %d to %d in %d s), GPU 0 use mean %.1f %% (%d samples), data wait about %.0f %%, GPU 0 peak %d MiB; GPU 1 use mean %.1f %%, peak %d MiB\", (b - a) / dt, a, b, dt, u0 / n0, n0, 100 - u0 / n0, m0, u1 / n1, m1;
       if (h != \"\" && hb > ha) printf \"; the head %.2f steps/s (%s)\", (hb - ha) / dt, h; printf \"\\n\"}' /tmp/data_wait_$LB.csv
")
echo "$(date -u +%FT%TZ) data_wait $LB: $out"
echo "$(date -u +%FT%TZ) DATA WAIT $LB $RUN: $out" >> "$L/events.log"
wait_pct=$(sed -nE 's/.*data wait about ([0-9]+) %.*/\1/p' <<< "$out")
if [ "$LB" = during ] && [ -n "$wait_pct" ] && [ "$wait_pct" -gt 10 ]; then
  echo "$(date -u +%FT%TZ) DATA WAIT ALARM $RUN: the data wait of the trainer is $wait_pct % during the 10k head (above 10 %): $out" >> "$L/events.log"
fi
