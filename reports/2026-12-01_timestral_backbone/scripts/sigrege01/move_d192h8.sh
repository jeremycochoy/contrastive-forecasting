#!/bin/bash
# The move and the code swap of timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k in ONE stop (cf#513, 2026-12-15, the
# orders of the orchestrator of about 11:00 UTC and the user: "fix the kernel!!! ... stop at the checkpoint and restart
# with the new kernel. Don't waste a single minute of trainign when doing the swap"). From cf-513v (the Hub stream, code
# fa01ce5e, torch attention at head size 24) to cf-513ah (the local copy, code 384eda78, the fused kernel of 8 heads of
# 24). Run it only after the word of the orchestrator, with the local copy of cf-513ah checked and its GPU free. In order:
#   1. wait for the next 5k save K of the trainer on cf-513v (its 2 files load), stop the trainer at once by its PID
#      (the stop file first, so supervise.sh starts no new trainer), then copy the pair to S3 (the arguments of its
#      puller) and check that the S3 record names both files;
#   2. stop its puller (its stop file, wait for its end, then move the stop file to another name);
#   3. on cf-513ah: in run.env CODE=code_384eda78, FLAGS with --data-root /workspace/gift, no TRAIN_LOOKAHEAD; the pair of
#      K from S3 into checkpoints/ (md5 = ETag);
#   4. start_trainer_only.sh on cf-513ah (supervise.sh resumes from the pair of K: files _r2), then the first lines.
# Each step prints one line. A failure before step 2 changes nothing on cf-513v.
#   bash move_d192h8.sh
set -uo pipefail
RUN=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; CF=/home/jupyter/cf_runs/cf-513; PY=/home/jupyter/rnd/.venv/bin/python3
SRC=root@180.189.55.43; SP=27377; DST=root@182.165.181.89; DP=40006; H=/workspace/cf513; R=$H/$RUN
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR"
xs() { timeout 300 ssh -n $O -p $SP $SRC "$@"; }
xd() { timeout 300 ssh -n $O -p $DP $DST "$@"; }
log() { echo "$(date -u +%FT%TZ) move: $*"; }
grep -q MATCH "$CF/head24_bench/code_384eda78_cf-513ah.log" 2> /dev/null || { log "ABORT: no checked copy of code_384eda78 on cf-513ah"; exit 2; }
xd "pgrep -f 'python3 .*/[t]rain[.]py ' > /dev/null" && { log "ABORT: a trainer runs on cf-513ah"; exit 2; }
log "jobs on cf-513ah before the move (they stay; the runner checks the memory after the start): $(xd "pgrep -af 'python3 .*/([t]rain_head|[s]core)[.]py ' | grep -o -E '[^ /]+_[0-9]+k[^ ]*\.pth' | sort -u | paste -sd' '; nvidia-smi --query-gpu=memory.used --format=csv,noheader")"
grep -q "READY" "$CF/rep0_scratch/logs/setup_local_cf-513ah.log" 2> /dev/null || { log "ABORT: the local copy of cf-513ah is not READY (sha256 check and head stream)"; exit 2; }
# 1. the next 5k save
step=$(xs "tail -n 1 $R/checkpoints/${RUN}_losses.csv | cut -d, -f1"); K=$(( (step / 5000 + 1) * 5 ))
log "the trainer on cf-513v is at step $step: the stop is at the ${K}k save; step time now: $(xs "grep -E '^\[' $R/logs/train.log | tail -n 1" | cut -c1-90)"
until xs "cd $R/checkpoints && [ -s ${RUN}_${K}k_optimizer.pth ] && OMP_NUM_THREADS=1 python3 -c \"import torch; torch.load('${RUN}_${K}k.pth', map_location='cpu'); s = torch.load('${RUN}_${K}k_optimizer.pth', map_location='cpu', weights_only=False); print(s['step'])\"" > /dev/null 2>&1; do sleep 10; done
log "the ${K}k pair is whole on cf-513v"
# 1b. stop the trainer at once (no lost step), then the S3 copy of the pair
xs "cd $R && echo \"\$(date -u +%FT%TZ) the runner: the move to cf-513ah at the ${K}k save\" >> logs/stop_at.log && touch stop && for p in \$(pgrep -f '^bash stop_at[.]sh'); do kill \$p; done; P=\$(cat trainer.pid); kill -TERM \$P; for i in \$(seq 1 30); do kill -0 \$P 2>/dev/null || break; sleep 1; done; kill -0 \$P 2>/dev/null && echo 'the trainer still runs' || echo \"the trainer \$P ended\"; grep -E '^\[' logs/train.log | tail -n 1"
log "the trainer on cf-513v stopped"
P=$(for p in $(pgrep -f 'pull_box(_v2)?[.]sh'); do [ "$(tr '\0' '\n' < /proc/$p/environ 2> /dev/null | grep '^RUN=')" = "RUN=$RUN" ] && echo $p; done | head -1)
[ -n "$P" ] || { log "ABORT: no puller of $RUN"; exit 2; }
env_of() { tr '\0' '\n' < /proc/$P/environ | sed -n "s/^$1=//p"; }
timeout 1200 "$PY" "$CF/tools_sigrege01/s3_box_copy.py" copy "$RUN" "$(env_of BOX)" "$(env_of BOX_PORT)" --stops "$(env_of STOPS)" \
  --box-h $H --record "$CF/$RUN/s3_box_record.tsv" $(env_of S3_ARGS) 2>&1 | tail -n 3 | cut -c1-160
grep -q -E "/${RUN}_${K}k_optimizer\.pth$" "$CF/$RUN/s3_box_record.tsv" && grep -q -E "/${RUN}_${K}k\.pth$" "$CF/$RUN/s3_box_record.tsv" \
  || { log "ABORT: the ${K}k pair is not in the S3 record"; exit 2; }
log "the ${K}k pair is in S3"
# 2. stop the puller of cf-513v
echo "$(date -u +%FT%TZ) the runner: the move of the run to cf-513ah at its ${K}k save" > "$CF/logs/stop_pull_$RUN"
for i in $(seq 1 90); do kill -0 "$P" 2> /dev/null || break; sleep 10; done
kill -0 "$P" 2> /dev/null && { log "ABORT: the puller of cf-513v runs after 15 min"; exit 2; }
mv "$CF/logs/stop_pull_$RUN" "$CF/logs/stop_pull_${RUN}_cf-513v_${K}k"
log "the puller of cf-513v ended"
# 3. cf-513ah: the run folder and the pair
xd "cd $R && sed -i -e 's#^CODE=.*#CODE=/workspace/cf513/code_384eda78#' -e 's#--schedule linear --width 192#--schedule linear --data-root /workspace/gift --width 192#' -e 's#^TRAIN_LOOKAHEAD=.*#TRAIN_LOOKAHEAD=#' run.env && grep -E '^(CODE|FLAGS|TRAIN_LOOKAHEAD)=' run.env" | cut -c1-200
# the pairs of the heads (copies from S3; a running head has loaded its backbone): the seed needs a folder with no .pth
xd "cd $R/checkpoints && ls *.pth 2> /dev/null | sed 's/^/remove the head copy /' && rm -f *.pth"
timeout 1200 "$PY" "$CF/tools_sigrege01/s3_box_copy.py" seed "$RUN" "$DST" "$DP" --step "$K" --folder checkpoints --card cf-513 --box-h $H 2>&1 | tail -n 1 | cut -c1-160
xd "cd $R/checkpoints && md5sum *.pth" | awk '{print $1, $2}' | sort -k2
# 4. the start on cf-513ah
(cd "$CF/runner" && ALLOW_HEADS=1 BOX=$DST BOX_PORT=$DP RUN=$RUN LABEL=cf-513ah ID=65993655 KEEP=10,20,40,60,80 SAVES="$(seq -s ' ' 5 5 80)" bash start_trainer_only.sh)
sleep 120
xd "cat $R/logs/supervise.log; tail -n 5 $R/logs/train.log | cut -c1-200; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader"
log "the run trains on cf-513ah from its ${K}k save (code 384eda78, the local copy)"
