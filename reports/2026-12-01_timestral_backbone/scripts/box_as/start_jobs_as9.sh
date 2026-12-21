#!/bin/bash
# cf#513, 2026-12-21: the start of jobs_as9.sh (the shared head queue, head_claims/README.md) with the order of the README:
#   1. [E] and [E+Lrep]: 80k, then the lowest step; 3. [S64] and [S128]: 80k first, then the lowest step; 4. blue and orange with the
#   sphere: 80k first, then the lowest step. ([C] + L_rep, item 2: no stop left on 2026-12-21 20:10 UTC: 10k, 20k and 40k done,
#   60k and 80k on cf-513ar.) SEED=1: a save that is not on the box comes from S3. BUSY: the jobs that run at the switch
#   ("<gpu>=head:<run>:<k>" or "<gpu>=score:<run>:<k>:<label>:<sha8>").
#   BUSY="0=head:<run>:80 1=head:<run>:80" bash start_jobs_as9.sh
set -uo pipefail
W=/home/jupyter/cf_runs/cf-513/runner/box_as; cd "$W" || exit 2
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BS=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
OS=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
L3=ts,ts_c8192,ts_c1024
RUNS="$E:0:32768:$L3 $EL:1:32768:$L3 $S64:x:32768:$L3 $S128:x:32768:$L3 $BS:x:32768:$L3 $OS:x:32768:$L3"
ORDER="$E:80 $EL:80 $E:10 $EL:10 $E:20 $EL:20 $E:40 $EL:40 $E:60 $EL:60 $S64:80 $S128:80 $S64:10 $S128:10 $S64:20 $S128:20 $S64:40 $S128:40 $S64:60 $S128:60 $BS:80 $OS:80 $BS:10 $OS:10 $BS:20 $OS:20 $BS:40 $OS:40 $BS:60 $OS:60"
PRIORITY=$(for x in $ORDER; do printf 'head:%s ' "$x"; done)
echo "$(date -u +%FT%TZ) RUNS=\"$RUNS\" QUEUE=\"$ORDER\" PRIORITY=\"$PRIORITY\" SEED=1 BUSY_INIT=\"${BUSY:-}\" setsid -f nohup bash jobs_as9.sh >> logs/jobs_as9.log 2>&1 < /dev/null" >> logs/jobs_as9_cmd.txt
RUNS="$RUNS" QUEUE="$ORDER" PRIORITY="$PRIORITY" SEED=1 BUSY_INIT="${BUSY:-}" setsid -f nohup bash jobs_as9.sh >> logs/jobs_as9.log 2>&1 < /dev/null
