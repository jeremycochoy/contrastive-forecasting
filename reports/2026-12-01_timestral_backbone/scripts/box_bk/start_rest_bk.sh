#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): the rest of start_bk.sh after its false abort of 23:19:37 UTC. start_bk.sh read one failed
# SSH call (kill -0 of the trainer PID, in its wait for 700 rows of the CSV) as the end of the trainer, and ended. The trainer (PID 18343)
# runs. This script runs the steps of start_bk.sh after that wait, with no new start: the first steps (first_steps.py) and the event
# TRAINER START, the 1k check (first_save_check.py) and the muP record of the first save (step 250).
#   setsid -f nohup bash start_rest_bk.sh <run> <GPU> >> logs/start_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN="${1:?}"; G="${2:?}"
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513; R=$H/$RUN
B=root@122.117.118.68; BP=39007; ID=67822973; LABEL=cf-513bk
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_rest_bk $RUN: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "TRAINER START ABORT $RUN: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
C=$L/start_checks_$RUN.txt
pid=$(xa "cat $R/trainer.pid"); [ -n "$pid" ] || fail "no trainer PID"
log "start_rest_bk.sh: the trainer PID $pid (no new start)"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
mkdir -p "$L/first_steps_$RUN"
scp -q -P "$BP" $O "$B:$R/logs/first_rows.tsv" "$B:$R/logs/first_gpu.csv" "$B:$R/logs/first_cpu.tsv" "$B:$R/logs/train.log" "$L/first_steps_$RUN/" || fail "no copy of the samples"
scp -q -P "$BP" $O "$B:$R/checkpoints/${RUN}_losses.csv" "$L/first_steps_$RUN/" || true
python3 "$W/first_steps.py" "$L/first_steps_$RUN/first_rows.tsv" "$L/first_steps_$RUN/first_gpu.csv" "$L/first_steps_$RUN/first_cpu.tsv" "$L/first_steps_$RUN/train.log" \
  > "$L/first_steps_$RUN/first_steps.txt" 2>&1
use=$(grep -o -E "^GPU use from step [0-9]+ to step [0-9]+: mean [0-9.]+" "$L/first_steps_$RUN/first_steps.txt" | awk '{print $NF}')
[ -n "$use" ] && echo "data wait from the GPU use: about $(python3 -c "print(f'{100 - $use:.0f}')") % of the step time (100 % minus the mean GPU use $use %)" >> "$L/first_steps_$RUN/first_steps.txt"
sed "s/^/$(date -u +%FT%TZ) start_bk $RUN: /" "$L/first_steps_$RUN/first_steps.txt"
ema=$(python3 -c "
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
print(f\"ema_tau at step {r[0]['step']}: {float(r[0]['ema_tau']):.10f}, at step {r[-1]['step']}: {float(r[-1]['ema_tau']):.10f}; loss at step {r[-1]['step']}: {float(r[-1]['loss']):.4f}\")" "$L/first_steps_$RUN/${RUN}_losses.csv" 2>&1)
log "$ema"
ev "TRAINER START $RUN on $LABEL GPU $G: $(grep -E '^(rate near|rate from|GPU use|peak|data wait)' "$L/first_steps_$RUN/first_steps.txt" | paste -sd';'); $ema"
# 6. the 1k check
scp -q -P "$BP" $O "$W/first_save_check.py" "$B:$R/first_save_check.py" || fail "no copy of first_save_check.py"
for i in $(seq 1 120); do xa "ls $R/checkpoints/ | grep -q -E '^${RUN}(_r[0-9]+)?_1k_optimizer[.]pth\$'" && break; sleep 15; done
sleep 20
save=$(xa "ls $R/checkpoints/ | grep -E '^${RUN}(_r[0-9]+)?_1k_optimizer[.]pth\$' | tail -n 1"); save=${save%_optimizer.pth}
[ -n "$save" ] || fail "no 1k save after 30 min"
T=600 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 first_save_check.py \$CODE checkpoints/$save.pth checkpoints/${save}_optimizer.pth -- \$FLAGS" > "$L/first_save_check_$RUN.txt" 2>&1
log "the 1k check: $(paste -sd'|' "$L/first_save_check_$RUN.txt" | cut -c1-400)"
if [ "$(tail -n 1 "$L/first_save_check_$RUN.txt")" = PASS ]; then
  ev "FIRST SAVE CHECK PASS $RUN (1k save): $(grep -E '^(save of|forecast_query)' "$L/first_save_check_$RUN.txt" | paste -sd';')"
else
  xa "touch $R/stop; kill -TERM \$(cat $R/trainer.pid)"
  ev "FIRST SAVE CHECK FAIL $RUN (1k save): THE TRAINER IS STOPPED: $(paste -sd';' "$L/first_save_check_$RUN.txt" | cut -c1-400)"
fi
# 7. the muP record of the first save of the trainer (<run>_0k.pth, step 250): the rule mup and the base of the FLAGS (check 1 of the brief)
s0=$(xa "ls $R/checkpoints/ | grep -E '^${RUN}(_r[0-9]+)?_0k[.]pth\$' | tail -n 1")
T=300 xa "cd $R && source run.env && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 -c \"
import sys, torch
sys.path.insert(0, sys.argv[1])
import model as M
r = M.mup_of(torch.load(sys.argv[2], map_location='cpu', weights_only=False))
s = torch.load(sys.argv[2][:-4] + '_optimizer.pth', map_location='cpu', weights_only=False)['step']
print(f'the muP record of {sys.argv[2].split(chr(47))[-1]} (step {s}): {r}')
print('PASS' if r == dict(base_width=256, base_layers=6, init_input=1.0, init_output=1.0, rule='mup') else 'FAIL')\" \$CODE checkpoints/$s0" > "$L/first_save_mup_$RUN.txt" 2>&1
log "the muP record of the first save: $(paste -sd'|' "$L/first_save_mup_$RUN.txt" | cut -c1-300)"
if [ "$(tail -n 1 "$L/first_save_mup_$RUN.txt")" = PASS ]; then ev "FIRST SAVE MUP RECORD PASS $RUN: $(head -n 1 "$L/first_save_mup_$RUN.txt")"
else ev "FIRST SAVE MUP RECORD FAIL $RUN: $(paste -sd';' "$L/first_save_mup_$RUN.txt" | cut -c1-300)"; fi
log "end (start_rest_bk.sh)"
