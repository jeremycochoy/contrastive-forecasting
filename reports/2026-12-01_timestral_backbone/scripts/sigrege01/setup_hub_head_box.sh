#!/bin/bash
# cf#513, 2026-12-15: the setup of a head box that reads the Hub, for the heads of the d192h8 run (the order of the
# orchestrator of 12:29 UTC: one more head box, a measured Hub link of 150 MB/s or more, a 60 GB disk and no local copy:
# the heads stream the Hub with 4 chunks in flight). In order:
#   1. first_steps_box_v2.sh: the SSH key, the first check, the Hub token (root only), the Hub gate with MIN=150. A FAIL
#      gets up to 2 more tries of hub_rate.sh; a third FAIL ends the setup;
#   2. setup_new_box.sh of the run (gcc, the GIFT-Eval data, code fa01ce5e, the run folder with its md5, setup_box.sh);
#   3. code_04a7ce72 with the md5 of its tree (the heads and the scores);
#   4. the check of run.env and score.env of the run on the box: HEAD_CODE and SCORE_CODE = code_04a7ce72, HEAD_FLAGS of
#      D2Z 15k, HEAD_LOOKAHEAD=4, MAX_HEADS=1;
#   5. the score loop of the run (all stops: it scores each stop with a heads/<k>k.done).
# The last line is READY or a FAIL line. head_dispatch_d192h8.sh gives stops to a READY box.
#   BOX=root@<ip> PORT=<port> LABEL=<label> ID=<vast id> bash setup_hub_head_box.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"
CF=/home/jupyter/cf_runs/cf-513; A=timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k; L=$CF/rep0_scratch/logs
S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts/sigrege01
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
# 1. the first steps and the Hub gate
MIN=150 BOX=$BOX PORT=$PORT LABEL=$LABEL ID=$ID TOKEN=/home/jupyter/cf_runs/cf-482/secrets/hf_token_agent.txt CODE=$CF/code_fa01ce5e \
  LOGS=$L timeout 1200 bash "$CF/runner/first_steps_box_v2.sh" > "$L/first_steps_$LABEL.log" 2>&1
grep -q "same as .*: yes" "$L/token_$LABEL.log" 2> /dev/null || { log "FAIL: the Hub token is not on the box"; exit 2; }
for t in 2 3; do
  grep -q "hub rate: PASS" "$L/hub_rate_$LABEL.log" 2> /dev/null && break
  log "the Hub gate, try $t (the last try: $(grep 'hub rate (token)' "$L/hub_rate_$LABEL.log" | tail -n 1 | grep -o 'network interfaces [0-9.]* MB/s'))"
  BOX=$BOX BOX_PORT=$PORT INDEX=$CF/code_fa01ce5e/gift_pretrain_index.json.gz MIN=150 timeout 700 bash "$S/hub_rate.sh" >> "$L/hub_rate_$LABEL.log" 2>&1
done
grep -q "hub rate: PASS" "$L/hub_rate_$LABEL.log" || { log "FAIL: the Hub gate (150 MB/s): $(grep -o 'network interfaces [0-9.]* MB/s' "$L/hub_rate_$LABEL.log" | paste -sd' ')"; exit 2; }
log "the Hub gate passes: $(grep -o 'network interfaces [0-9.]* MB/s' "$L/hub_rate_$LABEL.log" | paste -sd' ')"
# 2. the run folder
BOX=$BOX PORT=$PORT LABEL=$LABEL CODE=code_fa01ce5e RUN=$A LOGS=$L timeout 3600 bash "$CF/runner/setup_new_box.sh" > "$L/setup_new_box_$LABEL.log" 2>&1
grep -q "setup_done_$A written" "$L/setup_new_box_$LABEL.log" || { log "FAIL: the setup of $A: $(tail -n 1 "$L/setup_new_box_$LABEL.log")"; exit 2; }
log "setup_box.sh done (code fa01ce5e, the GIFT-Eval data and the run folder with their md5)"
# 3. code_04a7ce72
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
x "mkdir -p /workspace/cf513/code_04a7ce72"
timeout 3000 rsync -a --exclude .git --exclude __pycache__ -e "ssh -p $PORT $O" "$CF/code_04a7ce72/" "$BOX:/workspace/cf513/code_04a7ce72/" < /dev/null
a=$(cd "$CF/code_04a7ce72" && bash -c "$SUMS"); b=$(T=600 x "cd /workspace/cf513/code_04a7ce72 && $SUMS")
[ "$a" = "$b" ] && echo "$(date -u +%FT%TZ) md5 of the tree: elisa $a box $b MATCH" > "$L/code_04a7ce72_$LABEL.log" || { log "FAIL: code_04a7ce72 md5 $a $b"; exit 2; }
log "code_04a7ce72 md5 match $a"
# 4. the head and score settings
got=$(x "cd /workspace/cf513/$A && source run.env && source score.env && echo \"\$HEAD_CODE|\$HEAD_FLAGS|\$HEAD_LOOKAHEAD|\$MAX_HEADS|\$SCORE_CODE|\$CONTEXTS\"")
want="/workspace/cf513/code_04a7ce72|--covariates --schedule linear --steps 15000|4|1|/workspace/cf513/code_04a7ce72|full 1024"
[ "$got" = "$want" ] || { log "FAIL: run.env or score.env on the box: '$got'"; exit 2; }
log "run.env and score.env: $got"
# 5. the score loop of the run
x "cd /workspace/cf513/$A && mkdir -p logs heads eval results && setsid -f nohup bash score_loop.sh >> logs/score_loop.log 2>&1 < /dev/null; sleep 3; tail -n 1 logs/score_loop.log" \
  | grep -q "score: start" || { log "FAIL: no start of the score loop"; exit 2; }
log "READY: the score loop of the run runs; the box takes stops (head_dispatch_d192h8.sh)"
