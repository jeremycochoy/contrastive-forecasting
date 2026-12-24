#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md, checks 1 and 3 before the start), on GPU 0 of cf-513bk, before the trainer of [L9-Fixed]:
#   1. check_step1_bk.py model: the model and the AdamW of the FLAGS on the GPU (branch scales, rate multipliers, muP record);
#   2. a step-1 save of the trainer: a copy of the run folder in /workspace/cf513/step1_check with the FLAGS + "--save-at 1" (the same
#      run name, its own checkpoints/), run.sh (train_lookahead.py, the token of run.env, the allocator of the trainer). At the
#      <run>_0k_optimizer.pth (step 1) the script stops that trainer by its PID (trainer.pid);
#   3. check_step1_bk.py save on that save (CPU): the muP record (rule "mup"), the optimizer file, M.load_backbone.
# Then the .pth files of the check leave the box (its logs stay). The last line of logs/check_step1_bk.txt is PASS or FAIL; one event line.
#   setsid -f nohup bash check_step1_bk.sh >> logs/check_step1_bk.log 2>&1 < /dev/null
set -uo pipefail
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513; Q=$H/step1_check
RUN=timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k; D=$CF/box_train/$RUN
B=root@122.117.118.68; P=39007
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
x() { timeout "${T:-120}" ssh -n $O -p "$P" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) check_step1_bk: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "FAIL: $*"; echo "FAIL: $*" >> "$L/check_step1_bk.txt"; ev "STEP1 CHECK FAIL $RUN: $*"; exit 2; }
until grep -q "setup_bk: end" "$L/setup_bk.log" 2> /dev/null; do sleep 15; done
until grep -q "MATCH" "$L/code_756450d0_cf-513bk.log" 2> /dev/null; do sleep 10; done
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$D/run.env")
: > "$L/check_step1_bk.txt"
used=$(x "nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU 0 is not free: $used"
x "[ ! -e $Q ] && mkdir -p $Q/logs" || fail "$Q exists on the box"
timeout 300 rsync -a -e "ssh -p $P $O" "$D/" "$B:$Q/" < /dev/null || fail "rsync of the run folder"
scp -q -P "$P" $O "$W/check_step1_bk.py" "$B:$Q/check_step1_bk.py" || fail "no copy of check_step1_bk.py"
x "cd $Q && sed -i -E 's#^FLAGS=\"(.*)\"\$#FLAGS=\"\\1 --save-at 1\"#' run.env && grep -c -- '--save-at 1\"\$' run.env" | grep -q -x 1 || fail "no --save-at 1 in the run.env of the check folder"
log "1. the model of the FLAGS on GPU 0"
T=900 x "cd $Q && source run.env && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python3 check_step1_bk.py model \$CODE -- $FL" > "$L/check_step1_model.txt" 2>&1
cat "$L/check_step1_model.txt" >> "$L/check_step1_bk.txt"
[ "$(tail -n 1 "$L/check_step1_model.txt")" = PASS ] || fail "check_step1_bk.py model: $(tail -n 2 "$L/check_step1_model.txt" | paste -sd'|')"
log "2. the trainer for the step-1 save (GPU 0, the check folder)"
x "cd $Q && setsid -f nohup bash run.sh >> logs/train.log 2>&1 < /dev/null"
t0=$(date +%s); pid=""
for i in $(seq 1 120); do
  pid=$(x "cat $Q/trainer.pid 2> /dev/null")
  x "ls $Q/checkpoints/ 2> /dev/null | grep -q -x '${RUN}_0k_optimizer.pth'" && break
  x "grep -q -i -E 'out of memory|Traceback' $Q/logs/train.log" && break
  sleep 10
done
mem=$(x "nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits")
sleep 15
[ -n "$pid" ] && x "kill -TERM $pid; sleep 20; kill -0 $pid 2> /dev/null && kill -KILL $pid; true"
log "the trainer of the check (PID $pid) stopped after $(( $(date +%s) - t0 )) s; GPU 0 memory at the save: $mem MiB"
scp -q -P "$P" $O "$B:$Q/logs/train.log" "$L/check_step1_train.log" || true
scp -q -P "$P" $O "$B:$Q/checkpoints/${RUN}_losses.csv" "$L/check_step1_losses.csv" || true
x "ls $Q/checkpoints/ | grep -q -x '${RUN}_0k_optimizer.pth'" || fail "no step-1 save: $(tail -n 3 "$L/check_step1_train.log" 2> /dev/null | paste -sd'|' | cut -c1-400)"
{ echo "the trainer of the check: $(grep -m 1 'run.sh: python3' "$L/check_step1_train.log" | cut -c1-120)... --save-at 1 (PID $pid, GPU 0 memory $mem MiB at the save)"
  grep -m 1 ' parameters, ' "$L/check_step1_train.log"; grep -m 1 '^first batch' "$L/check_step1_train.log"; grep -m 1 'saved' "$L/check_step1_train.log"
  echo "the losses CSV of the check: $(wc -l < "$L/check_step1_losses.csv" 2> /dev/null) lines (train.py writes its rows each 200 steps)"; } >> "$L/check_step1_bk.txt"
log "3. the step-1 save"
T=900 x "cd $Q && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python3 check_step1_bk.py save \$CODE checkpoints/${RUN}_0k.pth -- $FL" > "$L/check_step1_save.txt" 2>&1
cat "$L/check_step1_save.txt" >> "$L/check_step1_bk.txt"
[ "$(tail -n 1 "$L/check_step1_save.txt")" = PASS ] || fail "check_step1_bk.py save: $(tail -n 2 "$L/check_step1_save.txt" | paste -sd'|')"
x "rm -f $Q/checkpoints/*.pth; ls $Q/checkpoints/"
log "the .pth files of the check folder are deleted"
echo PASS >> "$L/check_step1_bk.txt"
ev "STEP1 CHECK PASS $RUN: $(grep -E '^  (stack|all|AdamW|the muP)' "$L/check_step1_model.txt" | cut -c1-160 | paste -sd';'); the step-1 save: $(grep -E 'muP record' "$L/check_step1_save.txt" | cut -c1-200)"
log "end"
