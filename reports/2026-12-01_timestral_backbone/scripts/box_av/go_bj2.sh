#!/bin/bash
# cf#513, 2026-12-23: go_bj.sh v2 for cf-513bj (the orders of the orchestrator of about 20:24, 20:42 and 20:5x UTC: "No GPU waits, and the
# seed 3 80k head starts as soon as its save is in S3"). In order:
#   1. the seed 3 run folder on the box: code_f2c21236 (MATCH), run.env (the bg version run.env.token2: --data-root /workspace/gift, no
#      HEAD_LOOKAHEAD), score.env, score_one.sh, follow_heads.sh, head_lookahead.py (md5 = elisa);
#   2. wait for READY_cf-513bj ("READY: all sha256") and "prep_bj: end";
#   3. the claims of the GRU 80k head move from cf-513bi to this box (the old lines in logs/claim_gru80k_bi.txt). The bi head runs on
#      as the fallback;
#   4. jobs_box4.sh (HEADS_ONLY=1: the other scores go to the queue) from step 0 on the local copy. PRIORITY: the GRU 80k head (GPU 0),
#      the [F+Lrep] 40k head (GPU 1), the GRU 80k score ts, the seed 3 80k head, the seed 3 20k head, the 3 [F+Lrep] 40k scores, the
#      seed 3 40k head. The seed 3 10k head is last (QUEUE only: cf-513bg takes it after the [L9] 130k head). Each free GPU takes the
#      first item that can start;
#   5. q_free.sh for GPU 0 and GPU 1: a queue runner on each GPU when the dispatcher has no more job for it;
#   6. at the event HEAD START [row 6] 80k on cf-513bj: a rate of 1.5 steps/s or more stops the bi head (by PID: follow_heads.sh,
#      train_head.py, head_lookahead.py and head_sampler.sh on bi; the bi dispatcher and the bi head puller on elisa), the event
#      BI HEAD STOP. A lower rate or a HEAD PROBLEM: the event BI HEAD KEPT (no stop).
#   setsid -f nohup bash go_bj2.sh >> logs/go_bj.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_av; L=$W/logs; C=$L/claims; AC=$CF/ablation_claims; H=/workspace/cf513
B=root@76.100.228.184; P=23352; LABEL=cf-513bj; BI=root@174.78.228.101; BIP=41004
A6=timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru
R1=timestral_w32768_d512h8_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z80k
C3=timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC0_seed3
FILES="run.env score.env score_one.sh follow_heads.sh head_lookahead.py"
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
x() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
xi() { timeout "${T:-120}" ssh -n $O -p "$BIP" "$BI" "$@"; }
log() { echo "$(date -u +%FT%TZ) go_bj2: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
log "start"
# 1. the seed 3 run folder
BOX=$B PORT=$P SHA8=f2c21236 timeout 1800 bash "$W/copy_code_tar_av.sh" >> "$L/code_f2c21236_$LABEL.log" 2>&1
tail -n 1 "$L/code_f2c21236_$LABEL.log" | grep -q MATCH || { ev "BJ PREP FAIL: no code f2c21236"; exit 2; }
D=$CF/box_train/$C3; S=$L/c3_bj; rm -rf "$S"; mkdir -p "$S"
cp "$D/run.env.token2" "$S/run.env"; for f in score.env score_one.sh follow_heads.sh head_lookahead.py; do cp "$D/$f" "$S/$f"; done
x "mkdir -p $H/$C3/logs $H/$C3/heads $H/$C3/checkpoints $H/$C3/eval" || { ev "BJ PREP FAIL: no seed 3 run folder"; exit 2; }
for f in $FILES; do scp -q $O -P "$P" "$S/$f" "$B:$H/$C3/$f" || { ev "BJ PREP FAIL: no $f of seed 3"; exit 2; }; done
a=$(cd "$S" && md5sum $FILES | md5sum | cut -c1-32); b=$(x "cd $H/$C3 && md5sum $FILES | md5sum | cut -c1-32")
[ "$a" = "$b" ] || { ev "BJ PREP FAIL: the md5 of the seed 3 run folder (elisa $a, the box $b)"; exit 2; }
log "seed 3: code_f2c21236 MATCH, the run folder (md5 $a = elisa, run.env = run.env.token2 of box_train): $(x "cd $H/$C3 && source run.env > /dev/null 2>&1 && echo \"HEAD_CODE=\$HEAD_CODE; HEAD_FLAGS=\$HEAD_FLAGS; HEAD_LOOKAHEAD=\${HEAD_LOOKAHEAD:-none}\"")"
# 2. wait for the checked copy
log "wait for READY_$LABEL and the end of prep_bj.sh"
until grep -q '^.* READY: all sha256' "$L/READY_$LABEL" 2> /dev/null && grep -q 'prep_bj: end' "$L/prep_bj.log" 2> /dev/null; do
  grep -q "COPY CHECK FAIL $LABEL" "$L/events.log" 2> /dev/null && { log "the copy check failed: no heads"; exit 2; }
  grep -q 'prep_bj: FAIL' "$L/prep_bj.log" 2> /dev/null && { log "prep_bj.sh failed: no heads"; exit 2; }
  sleep 30
done
log "READY: $(cut -c1-80 "$L/READY_$LABEL")"
# 3. the claims of the GRU 80k head
{ echo "$(date -u +%FT%TZ) before the move to $LABEL:"; echo "ablation_claims owner.txt: $(cat "$AC/${A6}_80k/owner.txt" 2> /dev/null)"
  echo "logs/claims box: $(cat "$C/head_${A6}_80k/box" 2> /dev/null)"; } >> "$L/claim_gru80k_bi.txt"
mkdir -p "$AC/${A6}_80k" "$C/head_${A6}_80k"
echo "$LABEL 0 $(date -u +%FT%TZ)" > "$AC/${A6}_80k/owner.txt"; echo "$LABEL $(date -u +%FT%TZ)" > "$C/head_${A6}_80k/box"
log "the claims of the GRU 80k head: $LABEL (the bi head runs on as the fallback)"
for f in "$L/pull_head_${A6}_80k_head.log:bi" "$L/pull_head_${R1}_40k_head.log:bc"; do
  [ -e "${f%:*}" ] && mv "${f%:*}" "${f%.log:*}_${f##*:}.log"
done
# 4. the dispatcher
n0=$(wc -l < "$L/events.log")   # step 6 reads only the event lines after this line (HEAD PROBLEM lines have no box label)
PR="head:$A6:80 head:$R1:40 score:$A6:80:ts head:$C3:80 head:$C3:20 score:$R1:40:ts score:$R1:40:ts_c8192 score:$R1:40:ts_c1024 head:$C3:40"
cd "$W" && BOX=$B PORT=$P LABEL=$LABEL GPUS="0 1" JOB_STOPS="10 20 40 80" SEED=1 HEADS_ONLY=1 \
  RUNS="$A6:x:32768:x $R1:x:32768:x $C3:x:32768:x" RUN_STOPS="$A6=80 $R1=40 $C3=10,20,40,80" \
  QUEUE="$A6:80 $R1:40 $C3:80 $C3:20 $C3:40 $C3:10" PRIORITY="$PR" \
  setsid -f nohup bash jobs_box4.sh >> "$L/jobs_bj.log" 2>&1 < /dev/null
ev "BJ JOBS START: the dispatcher of $LABEL (jobs_box4.sh): GPU 0 the GRU 80k head, GPU 1 the [F+Lrep] 40k head (the local copy, from step 0), then GRU 80k ts, the seed 3 heads (80k first when its pair is in S3), the 3 [F+Lrep] 40k scores"
# 5. the queue runners of the free GPUs
for g in 0 1; do
  cd "$W" && X=bj G=$g MODE=jobs HEADS="$A6:80 $R1:40 $C3:80 $C3:20 $C3:40 $C3:10" setsid -f nohup bash q_free.sh >> "$L/q_free_bj_$g.log" 2>&1 < /dev/null
done
log "q_free.sh started for GPU 0 and GPU 1"
# 6. the bi head stop at the HEAD START of the bj GRU head
end=$(( $(date +%s) + 7200 ))
until line=$(tail -n +$((n0 + 1)) "$L/events.log" | grep -E '^[^ ]+ HEAD START \[row 6\] 80k on cf-513bj GPU 0|^[^ ]+ HEAD PROBLEM \[row 6\] 80k on GPU 0' | tail -n 1); [ -n "$line" ]; do
  [ "$(date +%s)" -lt "$end" ] || { ev "BI HEAD KEPT: no HEAD START of the GRU 80k head on $LABEL in 2 h"; exit 0; }
  sleep 30
done
case $line in *"HEAD PROBLEM"*) ev "BI HEAD KEPT: ${line#* }"; exit 0;; esac
rate=$(grep -o -E 'rate near step 300: [0-9.]+ steps/s' <<< "$line" | grep -o -E '[0-9.]+ steps' | cut -d' ' -f1)
log "the bj GRU head: ${line:0:240}"
if ! awk -v r="${rate:-0}" 'BEGIN{exit !(r >= 1.5)}'; then ev "BI HEAD KEPT: the bj GRU head rate is ${rate:-unknown} steps/s (less than 1.5)"; exit 0; fi
bistep=$(xi "grep -E '^\[ *[0-9]+\]' /workspace/cf513/$A6/logs/head_80k.log | tail -n 1" | cut -c1-90)
pids=$(xi "for p in \$(pgrep -f '[f]ollow_heads.sh'); do echo \$p; done; for p in \$(pgrep -f '[t]rain_head.py'); do echo \$p; done; for p in \$(pgrep -f '[h]ead_lookahead.py'); do echo \$p; done; for p in \$(pgrep -f '[h]ead_sampler.sh'); do echo \$p; done" | paste -sd' ')
log "bi: the head processes $pids (the last head line: $bistep)"
[ -n "$pids" ] && xi "ps -o pid=,args= -p $(tr ' ' ',' <<< "$pids") | cut -c1-120; kill $pids"
sleep 20
left=$(xi "pgrep -f '[t]rain_head.py|[f]ollow_heads.sh|[h]ead_lookahead.py|[h]ead_sampler.sh' | paste -sd' '; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader" | paste -sd' ')
log "bi after the stop: ${left:-nothing}"
for p in $(pgrep -f 'jobs_box2.sh|pull_head_v4.sh'); do
  tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep -q '^LABEL=cf-513bi$' || continue
  [ "$(ps -o ppid= -p "$p" | tr -d ' ')" = 1 ] || continue
  log "elisa: stop PID $p ($(ps -o args= -p "$p" | cut -c1-60))"; kill "$p"
done
ev "BI HEAD STOP: the bj GRU 80k head trains at $rate steps/s; the bi head stopped at '${bistep:0:60}' (bi after the stop: ${left:-nothing}); the bi dispatcher and the bi head puller stopped"
log "end"
