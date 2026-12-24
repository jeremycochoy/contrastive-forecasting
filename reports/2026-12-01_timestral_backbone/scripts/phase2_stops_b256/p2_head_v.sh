#!/bin/bash
# cf#513, 2026-12-16, Task A of run_phase2_stops_brief.md: the head of the phase-2 save <k> on cf-513v from the Hub,
# while the copy of GiftEvalPretrain runs on cf-513aj. The recipe of the 80k stop: train_head.py of code_3c5e53e4,
# --covariates --schedule linear --steps 15000 (D2Z 15k), resblock, the default seed, 256 rows of 32,768 values, through
# head_lookahead.py (HEAD_LOOKAHEAD=4 of run.env: the Hub, no local copy). In order:
#   1. the token of the second Hub account in /root/.cf513_hf_token2 on cf-513v (root only, md5 check, never printed):
#      the copy on cf-513aj reads the Hub with the first token;
#   2. the pair of the save from S3 (seed_save_to_head_box.py: each file through .part, md5 = ETag);
#   3. the 8 code files and the index of code_3c5e53e4 on cf-513v: md5 = git 3c5e53e4;
#   4. run.env on cf-513v: HF_TOKEN_FILE takes the environment first (the old and the new line go to this log); the
#      head lines of run.env and score.env must be those of the recipe;
#   5. no other job on the GPU of cf-513v;
#   6. head_sampler.sh, then follow_heads.sh with STOPS=<k> and HF_TOKEN_FILE=/root/.cf513_hf_token2, and the score
#      loop of the run (it scores a stop only when heads/<k>k.done exists: after the head);
#   7. the head log must say "256 windows of 32768 values";
#   8. the elisa puller pull_head_box_v2.sh <k> (the head final to S3, the 3 scores to elisa);
#   9. at 600 rows of the head CSV: the rate near step 300 and the peak GPU memory (head_rate.py).
# A failure prints ABORT and ends the script.
#   setsid -f nohup bash p2_head_v.sh <k> >> $CF/scratch_b256/logs/p2_head_v_<k>k.log 2>&1 < /dev/null
set -uo pipefail
K="${1:?}"
CF=/home/jupyter/cf_runs/cf-513; H=/workspace/cf513; P2=timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k; R=$H/$P2
V=root@180.189.55.43; VP=27377; LABEL=cf-513v; W=$CF/scratch_b256; L=$W/logs; SHA=3c5e53e41e6759123706a47155105f66c4bee10d
WT=$CF/runner/wt_sigrege01; PY=/home/jupyter/rnd/.venv/bin/python3; TOKEN2=/home/jupyter/contrastive-forecasting/experiments/hf_token.txt
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xv() { timeout "${T:-120}" ssh -n $O -p "$VP" "$V" "$@"; }
log() { echo "$(date -u +%FT%TZ) p2_head_v ${K}k: $*"; }
fail() { log "ABORT: $*"; exit 2; }
FILES="data.py kernels.py loss.py model.py score.py timestral_blocks.py train_head.py train.py gift_pretrain_index.json.gz"
log "start: the head of the phase-2 ${K}k save on $LABEL from the Hub"
# 1. the second token
[ -s "$TOKEN2" ] || fail "no file of the second token"
timeout 60 ssh $O -p "$VP" "$V" 'umask 077; cat > /root/.cf513_hf_token2.tmp && chmod 600 /root/.cf513_hf_token2.tmp && mv /root/.cf513_hf_token2.tmp /root/.cf513_hf_token2' < "$TOKEN2" \
  || fail "no copy of the second token"
a=$(md5sum < "$TOKEN2" | cut -c1-32); b=$(xv 'md5sum < /root/.cf513_hf_token2 | cut -c1-32; stat -c "%a %U" /root/.cf513_hf_token2' | paste -sd' ')
[ "$a" = "${b%% *}" ] || fail "the second token on $LABEL differs from the elisa file"
log "the second Hub token is in /root/.cf513_hf_token2 on $LABEL (mode/owner: ${b#* }): same as the elisa file: yes"
# 2. the save pair from S3
T=60 xv "mkdir -p $R/checkpoints"
timeout 3600 "$PY" "$CF/runner/seed_save_to_head_box.py" "$P2" "$V" "$VP" "$K" 2>&1 | tail -n 2 | sed "s/^/$(date -u +%FT%TZ) p2_head_v ${K}k: /"
save=$R/checkpoints/${P2}_${K}k.pth
T=300 xv "[ -s $save ] && [ -s ${save%.pth}_optimizer.pth ]" || fail "no pair of ${K}k on $LABEL"
log "the ${K}k pair on $LABEL: $(T=300 xv "md5sum $save | cut -c1-32")"
# 3. the code
want=$(cd "$WT" && for f in $FILES; do echo "$(git show "$SHA:$f" | md5sum | cut -c1-32)  $f"; done)
got=$(xv "cd $H/code_3c5e53e4 && md5sum $FILES")
[ -n "$got" ] && [ "$want" = "$got" ] || fail "code_3c5e53e4 on $LABEL: the md5 of the 8 code files and the index differ from git ${SHA:0:8}"
log "code_3c5e53e4 on $LABEL: the 8 code files and the index have the md5 of git ${SHA:0:8}"
# 4. run.env and score.env
log "run.env before: $(xv "grep -E '^HF_TOKEN_FILE=' $R/run.env")"
xv "cd $R && { grep -q '^HF_TOKEN_FILE=\\\${HF_TOKEN_FILE' run.env || { cp -p run.env run.env.before_token2 && sed -i 's#^HF_TOKEN_FILE=/root/.cf513_hf_token\$#HF_TOKEN_FILE=\${HF_TOKEN_FILE:-/root/.cf513_hf_token}#' run.env; }; }" || fail "the edit of run.env"
log "run.env after: $(xv "grep -E '^HF_TOKEN_FILE=' $R/run.env")"
got=$(xv "cd $R && source run.env && source score.env && echo \"\$HEAD_FLAGS|\$HEAD_LOOKAHEAD|\$HEAD_CODE|\$SCORE_CODE|\$CONTEXTS|\$MAX_HEADS|\$GIFT_EVAL\"")
log "run.env and score.env: $got"
[ "$got" = "--covariates --schedule linear --steps 15000|4|$H/code_3c5e53e4|$H/code_3c5e53e4|full 8192 1024|1|/workspace/gift-eval-data" ] \
  || fail "run.env and score.env on $LABEL: $got"
# 5. the GPU alone
busy=$(xv "pgrep -af 'python3 .*/([t]rain|[t]rain_head|[s]core)[.]py ' | cut -c1-120; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
[ "$(tail -n 1 <<< "$busy")" -lt 1000 ] && [ "$(wc -l <<< "$busy")" = 1 ] || fail "the GPU of $LABEL is not free: $(paste -sd'|' <<< "$busy")"
log "the GPU of $LABEL is free ($(tail -n 1 <<< "$busy") MiB used)"
# 6. the sampler, the follower and the score loop
csv=$R/heads/checkpoints/${P2}_${K}k_resblock_losses.csv; final=$R/heads/checkpoints/${P2}_${K}k_resblock_final.pth
scp -q -P "$VP" $O "$W/head_sampler.sh" "$V:$R/head_sampler.sh" || fail "no copy of head_sampler.sh"
xv "cd $R && mkdir -p logs heads && (setsid -f nohup bash head_sampler.sh $R $K $csv $final 0 >> logs/head_sampler.log 2>&1 < /dev/null) \
  && (STOPS=$K HF_TOKEN_FILE=/root/.cf513_hf_token2 setsid -f nohup bash follow_heads.sh >> logs/follow_heads.log 2>&1 < /dev/null) \
  && { for p in \$(pgrep -f '^bash score_loop[.]sh'); do readlink /proc/\$p/cwd; done | grep -q -x $R || (setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null); } \
  && sleep 30 && tail -n 3 logs/follow_heads.log" | sed "s/^/$(date -u +%FT%TZ) p2_head_v ${K}k: on $LABEL: /"
# 7. the head log
seen=""; for i in $(seq 1 60); do
  seen=$(xv "grep -h -m 1 -o '[0-9,]* steps of [0-9]* windows of [0-9]* values' $R/logs/head_${K}k.log 2> /dev/null"); [ -n "$seen" ] && break; sleep 15
done
[ "${seen#* steps of }" = "256 windows of 32768 values" ] || fail "the head log says '${seen:-nothing in 15 min}', not '256 windows of 32768 values'"
tok=$(xv "p=\$(pgrep -f 'train_head[.]py --backbone $save ' | head -n 1); [ -n \"\$p\" ] && [ \"\$(tr '\\0' '\\n' < /proc/\$p/environ | sed -n 's/^HF_TOKEN=//p')\" = \"\$(cat /root/.cf513_hf_token2)\" ] && echo yes || echo no")
log "the head trains: $seen (save ${P2}_${K}k); the head reads the Hub with the second token: $tok"
# 8. the elisa puller of the stop
(cd "$CF/runner" && BOX=$V PORT=$VP RUN=$P2 LABEL=$LABEL SHA=3c5e53e4 LABELS="b4 b4_c8192 b4_c1024" SLEEP=300 \
  setsid -f nohup bash pull_head_box_v2.sh "$K" >> "$L/pull_p2_${K}k_$LABEL.log" 2>&1 < /dev/null)
log "the elisa puller of ${K}k started (log pull_p2_${K}k_$LABEL.log)"
# 9. the rate near step 300 and the peak memory
until [ "$(xv "tail -n 1 $R/logs/head${K}_rows.tsv | cut -d' ' -f2")" -ge 600 ] 2> /dev/null; do sleep 60; done
mkdir -p "$L/p2_head_v_${K}k"
scp -q -P "$VP" $O "$V:$R/logs/head${K}_rows.tsv" "$V:$R/logs/head${K}_gpu.csv" "$L/p2_head_v_${K}k/" || fail "no copy of the samples"
python3 "$W/head_rate.py" "$L/p2_head_v_${K}k/head${K}_rows.tsv" "$L/p2_head_v_${K}k/head${K}_gpu.csv" | sed "s/^/$(date -u +%FT%TZ) p2_head_v ${K}k: /"
log "end of the start: the head trains; follow_heads.sh writes heads/${K}k.done at its end, then score_loop.sh makes the 3 scores"
