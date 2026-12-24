#!/bin/bash
# cf#513, 2026-12-21 (runner 2): the change of trainer on elisa GPU 0 from S64S to S128S (the order of the orchestrator: the
# sphere trainers one at a time, S64S first, then S128S). It waits for the end of the trainer of S64S (its file stop of
# stop_at.sh after the 80k save, and no trainer process). With no whole 80k pair, it ends (the runner decides). Then:
# make_run_sphere.sh S128S <code of f2c21236> (checks a, 2, 4, and on the idle GPU 0 checks 3, b and c), the args of S128 on
# e2c14843 against S128S on f2c21236 (args_cross_check.py), and start_small.sh S128S when each check passes. One line per
# step to logs/chain_sphere.log. The file STOP_CHAIN of w32k_small ends it.
#   setsid -f nohup bash chain_sphere.sh >> logs/chain_sphere.log 2>&1 < /dev/null
W=/home/jupyter/cf_runs/cf-513/w32k_small; CF=/home/jupyter/cf_runs/cf-513; CODE=$CF/elisa_code/code_f2c21236
log() { echo "$(date -u +%FT%TZ) chain_sphere: $*"; }
D64S=$(TAG=S64S; source "$W/small_env.sh"; echo "$D"); R64S=$(basename "$D64S")
D128S=$(TAG=S128S; source "$W/small_env.sh"; echo "$D")
D128=$(TAG=S128; source "$W/small_env.sh"; echo "$D")
log "start: wait for the end of the S64S trainer ($R64S)"
while true; do
  [ -e "$W/STOP_CHAIN" ] && { log "STOP_CHAIN: end"; exit 0; }
  p=$(cat "$D64S/trainer.pid" 2> /dev/null)
  if [ -e "$D64S/stop" ] && ! kill -0 "$p" 2> /dev/null; then break; fi
  sleep 60
done
log "the S64S trainer ended (the file stop, no process $p); the last step of its losses CSV: $(tail -n 1 "$D64S/checkpoints/${R64S}_losses.csv" | cut -d, -f1)"
if ! OMP_NUM_THREADS=1 python3 -c "
import sys, torch
torch.load(sys.argv[1], map_location='cpu')
s = torch.load(sys.argv[2], map_location='cpu', weights_only=False)
assert s['step'] == 80000, s['step']" "$D64S/checkpoints/${R64S}_80k.pth" "$D64S/checkpoints/${R64S}_80k_optimizer.pth" 2> /dev/null; then
  log "NO WHOLE 80k PAIR of S64S: no start of S128S (the runner decides)"; exit 1
fi
log "the 80k pair of S64S loads (step 80000)"
sleep 30
n=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$n" -eq 0 ] || { log "GPU 0 has $n process(es): no check on GPU 0, no start (the runner decides)"; exit 1; }
log "make_run_sphere.sh S128S $CODE (logs/make_run_S128S.log)"
(cd "$W" && bash make_run_sphere.sh S128S "$CODE" > logs/make_run_S128S.log 2>&1); rc=$?
M=$W/logs/make_run_S128S.log
(cd /tmp && python3 "$W/args_cross_check.py" "$CF/code_e2c14843" "$D128/run.env" "$CODE" "$D128S/run.env" \
  > "$W/logs/args_cross_S128_S128S.txt" 2>&1)
pass=0
[ "$rc" -eq 0 ] && grep -q "PASS: the differences are only in latent_sphere, run_name" "$M" && grep -q "^Check 2: .*: PASS$" "$M" \
  && grep -q "^same revision: PASS" "$M" && [ "$(grep -c -E '^  tests/test_kernels.py::.* PASSED' "$M")" -eq 5 ] \
  && grep -q "^PASS: b1 b2 b3 b4 c = 1 1 1 1 1" "$M" && grep -q "^  [0-9]* args equal, 2 differ" "$W/logs/args_cross_S128_S128S.txt" \
  && grep -q "^  latent_sphere: A false, B true" "$W/logs/args_cross_S128_S128S.txt" && pass=1
if [ "$pass" != 1 ]; then
  log "A CHECK OF S128S FAILED (rc $rc; make_run_S128S.log, args_cross_S128_S128S.txt): no start (the runner decides)"; exit 1
fi
log "each check of S128S passes: start_small.sh S128S"
(cd "$W" && bash start_small.sh S128S) 2>&1 | sed 's/^/  /'
sleep 20
log "S128S trainer: $(cat "$D128S/trainer.pid" 2> /dev/null), $(head -n 3 "$D128S/logs/train.log" 2> /dev/null | tail -n 1 | cut -c1-120)"
log "end"
