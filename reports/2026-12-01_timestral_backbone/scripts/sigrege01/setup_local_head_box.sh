#!/bin/bash
# The setup of a head box with a local copy of GiftEvalPretrain for the 2 runs of the second stage of cf#513 (option B of
# the orchestrator, 2026-12-14 about 19:20 UTC). In order:
#   1. first_steps_box.sh: the SSH key, the first check, the Hub token (root only), the Hub gate (80 MB/s; a FAIL ends it);
#   2. copy_gift.sh on the box (the local copy into /workspace/gift, in the background on the box);
#   3. setup_new_box.sh of the run with L_rep (gcc, the GIFT-Eval data, code fa01ce5e, setup_box.sh), then setup_box.sh
#      of the run with no L_rep (its run folder);
#   4. in run.env of both runs on the box, after their md5 check: HEAD_FLAGS="--covariates --data-root /workspace/gift" and
#      no HEAD_LOOKAHEAD (the heads read the local copy);
#   5. the check folder /workspace/stage2_check; at the end of the copy: check_local_copy.py --sha256, and the md5 of
#      the first 3 batches of the head stream from the local copy against the Hub stream (head_batch_md5_cf-513y.log).
# The last line is READY or a FAIL line.
#   BOX=root@<ip> PORT=<port> LABEL=<label> ID=<vast id> bash setup_local_head_box.sh
set -uo pipefail
BOX="${BOX:?}"; PORT="${PORT:?}"; LABEL="${LABEL:?}"; ID="${ID:?}"
CF=/home/jupyter/cf_runs/cf-513; L=$CF/head_boxes/logs; S=$CF/runner/wt_sigrege01/reports/2026-12-01_timestral_backbone/scripts
A=timestral_w8192_align_rep1c_cov_d2z80k; B=timestral_w8192_align_cov_rep0_d2z80k
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-300}" ssh -n $O -p "$PORT" "$BOX" "$@"; }
log() { echo "$(date -u +%FT%TZ) $LABEL: $*"; }
WANT="0 fb1e7c9e1e9226b03c05076df6fb8014 1 83dc7dfde797f1309b360955c1f7eaa1 2 9efb1e7762364464f0a3ade1abfa1495"
BOX=$BOX PORT=$PORT LABEL=$LABEL ID=$ID TOKEN=/home/jupyter/cf_runs/cf-482/secrets/hf_token_agent.txt CODE=$CF/code_fa01ce5e \
  LOGS=$L timeout 1200 bash "$CF/runner/first_steps_box.sh" > "$L/first_steps_$LABEL.log" 2>&1
grep -q "hub rate: PASS" "$L/first_steps_$LABEL.log" || { log "FAIL: the Hub gate: $(grep 'hub rate (token)' "$L/first_steps_$LABEL.log" | tail -n 1 | cut -c1-160)"; exit 2; }
log "the Hub gate passes: $(grep -o 'network interfaces [0-9.]* MB/s' "$L/first_steps_$LABEL.log" | tail -n 1)"
scp -q $O -P "$PORT" "$S/box/copy_gift.sh" "$BOX:/workspace/copy_gift.sh" || { log "FAIL: no copy of copy_gift.sh"; exit 2; }
x "mkdir -p /workspace/logs && setsid -f nohup bash /workspace/copy_gift.sh > /workspace/logs/copy_gift.log 2>&1 < /dev/null" || { log "FAIL: no start of the copy"; exit 2; }
log "the copy of GiftEvalPretrain started"
BOX=$BOX PORT=$PORT LABEL=$LABEL CODE=code_fa01ce5e RUN=$A LOGS=$L timeout 3600 bash "$CF/runner/setup_new_box.sh" > "$L/setup_new_box_$LABEL.log" 2>&1
grep -q "setup_done_$A written" "$L/setup_new_box_$LABEL.log" || { log "FAIL: the setup of $A: $(tail -n 1 "$L/setup_new_box_$LABEL.log")"; exit 2; }
CF=$CF BOX=$BOX BOX_PORT=$PORT CODE=code_fa01ce5e RUN=$B timeout 3000 bash "$CF/tools_sigrege01/setup_box.sh" > "$L/setup_${LABEL}_${B}_fa01ce5e.log" 2>&1
grep -q "setup_done_$B written" "$L/setup_${LABEL}_${B}_fa01ce5e.log" || { log "FAIL: the setup of $B: $(tail -n 1 "$L/setup_${LABEL}_${B}_fa01ce5e.log")"; exit 2; }
log "setup_box.sh done for both runs (code and run folders with their md5)"
for r in $A $B; do
  x "cd /workspace/cf513/$r && sed -i -e 's#^HEAD_FLAGS=\"--covariates\"\$#HEAD_FLAGS=\"--covariates --data-root /workspace/gift\"#' -e 's#^HEAD_LOOKAHEAD=4\$#HEAD_LOOKAHEAD=#' run.env && grep -E '^HEAD_(FLAGS|LOOKAHEAD)=' run.env | paste -sd' '" | sed "s/^/$(date -u +%FT%TZ) $LABEL: $r run.env: /"
done
x "mkdir -p /workspace/stage2_check/code" && scp -q $O -P "$PORT" "$CF/code_fa01ce5e/data.py" "$CF/code_fa01ce5e/gift_pretrain_index.json.gz" "$BOX:/workspace/stage2_check/code/" \
  && scp -q $O -P "$PORT" "$S/box/check_local_copy.py" "$S/box/head_batch_md5.py" "$BOX:/workspace/stage2_check/" || { log "FAIL: no check folder"; exit 2; }
end=$(( $(date +%s) + 5 * 3600 ))
until x "grep -q 'copy: end:' /workspace/logs/copy_gift.log" 2> /dev/null; do
  [ "$(date +%s)" -lt "$end" ] || { log "FAIL: no end of the copy after 5 h: $(x 'tail -n 1 /workspace/logs/copy_gift.log')"; exit 2; }
  sleep 60
done
scp -q $O -P "$PORT" "$BOX:/workspace/logs/copy_gift.log" "$L/copy_gift_$LABEL.log"
log "copy: $(grep -E 'end:' "$L/copy_gift_$LABEL.log" | tail -n 1 | cut -c1-160)"
T=3000 x 'cd /workspace/stage2_check && HF_TOKEN=$(cat /root/.cf513_hf_token) /workspace/hf_venv/bin/python3 check_local_copy.py /workspace/gift code/gift_pretrain_index.json.gz --sha256 --workers 4 2>&1 | grep -v Warning; echo "rc ${PIPESTATUS[0]}"' > "$L/check_local_copy_$LABEL.log" 2>&1
grep -q "local copy: PASS" "$L/check_local_copy_$LABEL.log" || { log "FAIL: the check of the copy: $(tail -n 3 "$L/check_local_copy_$LABEL.log" | paste -sd' ')"; exit 2; }
log "the check of the copy: PASS"
got=$(T=600 x 'cd /workspace/stage2_check && OMP_NUM_THREADS=2 timeout 500 python3 -W ignore head_batch_md5.py code --data-root /workspace/gift --batches 3 2>&1 | grep -E "^[0-9] [0-9a-f]{32}" | cut -d" " -f1,2' | paste -sd' ')
echo "$got" > "$L/head_batch_md5_$LABEL.log"
[ "$got" = "$WANT" ] || { log "FAIL: the head stream of the local copy is not that of the Hub: $got"; exit 2; }
log "READY: the head stream of the local copy = the Hub stream (3 batches)"
