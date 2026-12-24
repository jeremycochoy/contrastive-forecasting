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
# v2 (20:15 UTC): the shared head queue of the 4 boxes (/home/jupyter/cf_runs/cf-513/head_claims/README.md). RUNS: each run of the
# README with its 5 stops; ORDER: the order of the README (rule 4): [E] and [E+Lrep] (80k when it exists, then the lowest step;
# [E] first at one step), [C] + L_rep (the stops left), [S64] and [S128] (80k first, then the lowest step), blue and orange with
# the sphere (80k first, then the lowest step). The claims of the other boxes take their stops out (jobs_at.sh).
S5=10,20,40,60,80
RUNS="$E:$S5:32768:$LABS:[E] $EL:$S5:32768:$LABS:[E+Lrep] $REP:$S5:32768:$LABS:[C]+L_rep $S64:$S5:32768:$LABS:[S64]"
[ -s "$W/runs/$S128/run.env" ] && RUNS="$RUNS $S128:$S5:32768:$LABS:[S128]"
RUNS="$RUNS $BLUE:$S5:32768:$LABS:blue $ORANGE:$S5:32768:$LABS:orange"
P3="$S64"; [ -s "$W/runs/$S128/run.env" ] && P3="$S64 $S128"
ORDER="$E:80 $EL:80"
for k in 10 20 40 60; do ORDER="$ORDER $E:$k $EL:$k"; done
for k in 10 20 40 60 80; do ORDER="$ORDER $REP:$k"; done
for r in $P3; do ORDER="$ORDER $r:80"; done
for k in 10 20 40 60; do for r in $P3; do ORDER="$ORDER $r:$k"; done; done
ORDER="$ORDER $BLUE:80 $ORANGE:80"
for k in 10 20 40 60; do ORDER="$ORDER $BLUE:$k $ORANGE:$k"; done
# v3 (22:55 UTC): "Consolidation on one box" (head_claims/README.md): cf-513at finishes the jobs that run now ([E+Lrep] 20k scores,
# [E+Lrep] 40k head and scores) and takes one more stop only if it is an [S64] or [S128] stop that ends at most 15 min after them:
# an [S64] stop (head about 40 min, scores about 17 min, from about 23:12 UTC on the free GPU). No blue or orange stop.
# 23:00 UTC: cf-513as claimed [S64] 40k at 22:57:42; the orchestrator: take [S64] 60k (the same duration) if it is open, no [S128].
ORDER="$EL:20 $EL:40 $S64:60"
PIN="$EL:40:1 $S64:60:0"   # the 40k scores of [E+Lrep] on GPU 1 after its head, [S64] 60k on GPU 0
cd "$W" && RUNS="$RUNS" ORDER="$ORDER" PIN="$PIN" setsid -f nohup bash jobs_at.sh >> logs/jobs_at.log 2>&1 < /dev/null
sleep 2; pgrep -f 'bash jobs_at[.]sh' | tr '\n' ' '; echo
