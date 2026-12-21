#!/bin/bash
# cf#513, 2026-12-21 (run_box_au_small_brief.md): the start of the dispatcher jobs_au.sh of the box cf-513au, with RUNS and ORDER. v2 (the
# order of the orchestrator, 21:3x UTC: "follow the order in head_claims/README.md: [E] and [E+Lrep] stops come first [...] The [S128]
# stops come after those"): ORDER is the order of the README: [E] and [E+Lrep] 80k, then the lowest step; [C] + L_rep; [S64] and [S128],
# 80k first, then the lowest step; blue and orange 80k, then the lowest step.
# A new start reads the box (heads done, scores done, the jobs that run). GPU 0 holds the [S128] trainer: logs/HOLD_gpu0.
#   bash run_jobs_au.sh   (it starts jobs_au.sh with setsid; the log: logs/jobs_au.log)
W=/home/jupyter/cf_runs/cf-513/runner/box_au
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
ORANGE=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
LABS=ts,ts_c8192,ts_c1024
RUNS="$S64:20,40,60,80:32768:$LABS:[S64] $S128:10,20,40,60,80:32768:$LABS:[S128]"
RUNS="$RUNS $E:10,20,40,60,80:32768:$LABS:[E] $EL:10,20,40,60,80:32768:$LABS:[E+Lrep] $REP:10,20,40,60,80:32768:$LABS:[C]+L_rep"
RUNS="$RUNS $BLUE:10,20,40,60,80:32768:$LABS:blue $ORANGE:10,20,40,60,80:32768:$LABS:orange"
ORDER="$E:80 $EL:80"
for k in 10 20 40 60; do ORDER="$ORDER $E:$k $EL:$k"; done
for k in 10 20 40 60 80; do ORDER="$ORDER $REP:$k"; done
ORDER="$ORDER $S64:80 $S128:80 $S128:10"
for k in 20 40 60; do ORDER="$ORDER $S64:$k $S128:$k"; done
ORDER="$ORDER $BLUE:80 $ORANGE:80"
for k in 10 20 40 60; do ORDER="$ORDER $BLUE:$k $ORANGE:$k"; done
cd "$W" && RUNS="$RUNS" ORDER="$ORDER" setsid -f nohup bash jobs_au.sh >> logs/jobs_au.log 2>&1 < /dev/null
sleep 2; pgrep -f 'bash jobs_au[.]sh' | tr '\n' ' '; echo
