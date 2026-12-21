#!/bin/bash
# cf#513, 2026-12-21 (run_box_at_heads_brief.md): the start of the dispatcher jobs_at.sh of the head box cf-513at, with RUNS and
# ORDER of the brief and of the order 1 of the orchestrator (14:2x UTC). A new start reads the box (heads done, scores done, the jobs
# that run), so a new start with more runs (for example [S128] when its trainer starts) keeps the state.
#   bash run_jobs_at.sh   (it starts jobs_at.sh with setsid; the log: logs/jobs_at.log)
W=/home/jupyter/cf_runs/cf-513/runner/box_at
REP=timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k
E=timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
EL=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S64=timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
S128=timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
BLUE=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
ORANGE=timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k
LABS=ts,ts_c8192,ts_c1024
RUNS="$REP:20:32768:$LABS:[C]+L_rep $E:10,20,40,60:32768:$LABS:[E] $EL:10,20,40,60:32768:$LABS:[E+Lrep] $S64:10,20,40,60,80:32768:$LABS:[S64]"
P2="$S64"; [ -s "$W/runs/$S128/run.env" ] && { RUNS="$RUNS $S128:10,20,40,60,80:32768:$LABS:[S128]"; P2="$S64 $S128"; }
RUNS="$RUNS $BLUE:10,20,40,60:32768:$LABS:blue $ORANGE:10,20,40,60:32768:$LABS:orange"
ORDER="$REP:20"
for k in 10 20 40 60; do ORDER="$ORDER $E:$k $EL:$k"; done
for k in 10 20 40 60 80; do for r in $P2; do ORDER="$ORDER $r:$k"; done; done
for k in 10 20 40 60; do ORDER="$ORDER $BLUE:$k $ORANGE:$k"; done
cd "$W" && RUNS="$RUNS" ORDER="$ORDER" setsid -f nohup bash jobs_at.sh >> logs/jobs_at.log 2>&1 < /dev/null
sleep 2; pgrep -f 'bash jobs_at[.]sh' | tr '\n' ' '; echo
