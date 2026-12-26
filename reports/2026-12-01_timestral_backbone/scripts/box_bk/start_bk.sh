#!/bin/bash
# cf#513, 2026-12-24 (run_box_bk_l9fixed_brief.md): start_be.sh of runner/box_av for cf-513bk ([L9-Fixed] on GPU 0). Its changes: the box, the
# port, the vast id, the label and the folder; the elisa copy of the code is the snapshot $CF/code_<sha8> of the brief; the OOM text (32 GB
# GPUs); the puller to 130k (STOPS 5..130, the optimizer files of 10, 20, 40, 80, 130 and of the newest save); after the 1k check, the
# muP record of the first save of the trainer (<run>_0k.pth, step 250) must have the rule mup (check 1 of the brief).
# The text of start_be.sh: start_bb.sh for cf-513be (the order of the orchestrator of about 00:20 UTC): only the box, the port, the vast id and the label change.
# cf#513, 2026-12-22 (run_box_av_f_brief.md): start_as.sh of box_as for cf-513av (4x RTX PRO 6000 WS): the start of one trainer ([F] on
# GPU 0, [F+Lrep] on GPU 1) right after the check of the local copy, after the checks 1 to 3 of the brief and after the message
# "start [F]" of the orchestrator (the runner then writes logs/GO_<run>: no GO file, no start). The text of start_as.sh, with these
# changes:
#   - the box cf-513av; the folder runner/box_av; the private snapshot runner/box_av/code_3f3945b4;
#   - the first batch: an information line (the first batch of [E] and [E+Lrep]: 41 target rows, 12 past covariate rows, 0 padding
#     rows of the 53 GiftEvalPretrain rows), not a check of this brief;
#   - the OOM text (95 GB GPUs); MAX_HOURS 60 of the puller (a run of about 20 h);
#   - SKIP_READY=1: no wait for the check of the local copy (the Hub stream); the environment check reads TRAIN_LOOKAHEAD of run.env.
# The text of start_as.sh: start_ar.sh of box_ar, with the allocator of the trainer from run.env (TRAIN_ALLOC_CONF: none for run 0,
# expandable_segments:True for run 1). The text of start_ar.sh: start_aq.sh of w32k_fb32, with oom_guard.sh in the run folder on the
# box (at a line "out of memory" in train.log it writes the file stop: supervise.sh then starts no trainer; the event TRAINER OOM),
# the data wait of the first 600 steps (100 % minus the mean GPU use, in logs/first_steps_<run>/first_steps.txt and in the event
# TRAINER START), and no PEAK ALARM line.
# The steps of start_aq.sh, in order:
#   1. the run folder box_train/<run> to the box, md5 of the tree on both sides; the code folder of run.env on the box
#      with the md5 of the elisa snapshot; setup_done_<run>;
#   2. the GPU of the run is free (nvidia-smi -i <GPU>), and run.env gives that GPU;
#   3. supervise.sh, stop_at.sh and oom_guard.sh in the run folder, then the elisa puller pull_box_v2.sh (each save to S3,
#      md5 = ETag; the optimizer files of 10, 20, 40, 60, 80 and of the newest save; a poll each 5 min);
#   4. train_sampler.sh on the GPU; the trainer must run on the GPU (CUDA_VISIBLE_DEVICES in its environment);
#   5. the first log lines (the flags, the model line, the first batch) to logs/start_checks_<run>.txt; at 700 rows of the
#      CSV: first_steps.py (the rate near step 300, the rate and the GPU use from step ~100 to step 600, the peak memory)
#      and an event line;
#   6. at the 1k save, first_save_check.py on the box (each AdamW state finite, the L2 norm of forecast_query above 0, its
#      exp_avg_sq). At a FAIL: the file stop and SIGTERM to the trainer at once, and an event line.
# A failure prints ABORT, writes an event line and ends the script.
#   setsid -f nohup bash start_av.sh <run> <GPU> >> logs/start_<run>.log 2>&1 < /dev/null
set -uo pipefail
RUN="${1:?}"; G="${2:?}"
CF=/home/jupyter/cf_runs/cf-513; W=$CF/runner/box_bk; L=$W/logs; H=/workspace/cf513; R=$H/$RUN
B=root@122.117.118.68; BP=39007; ID=67822973; LABEL=cf-513bk
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30"
xa() { timeout "${T:-120}" ssh -n $O -p "$BP" "$B" "$@"; }
log() { echo "$(date -u +%FT%TZ) start_bk $RUN: $*"; }
ev() { echo "$(date -u +%FT%TZ) $*" >> "$L/events.log"; log "EVENT $*"; }
fail() { log "ABORT: $*"; ev "TRAINER START ABORT $RUN: $*"; exit 2; }
SUMS='find . -path ./.git -prune -o -type f ! -path "*/__pycache__/*" -print0 | LC_ALL=C sort -z | xargs -0 md5sum | md5sum | cut -c1-32'
C=$L/start_checks_$RUN.txt
log "start on GPU $G"
end=$(( $(date +%s) + 3 * 3600 ))
# SKIP_READY=1 (the order of the user of 2026-12-22 11:5x UTC: the trainers start NOW on the Hub stream, the copy goes on beside them):
# no wait for the check of the local copy. Else: wait for it (ready_av.sh) up to 3 h, so the trainer starts right after it.
[ "${SKIP_READY:-0}" = 1 ] && log "SKIP_READY=1: no wait for READY_$LABEL (the Hub stream: FLAGS with no --data-root)"
until [ "${SKIP_READY:-0}" = 1 ] || [ -s "$L/READY_$LABEL" ]; do
  grep -q "COPY CHECK FAIL" "$L/events.log" 2> /dev/null && fail "the check of the local copy failed (events.log)"
  [ "$(date +%s)" -lt "$end" ] || fail "no READY_$LABEL after 3 h (the check of the local copy)"
  sleep 20
done
[ -s "$L/READY_$LABEL" ] && log "READY_$LABEL: $(cat "$L/READY_$LABEL")"
# the checks 1 to 3 of the brief and the message "start [F]": the GO file of the run (written by the runner), up to 3 h
until [ -s "$L/GO_$RUN" ]; do
  [ -e "$L/NOGO_$RUN" ] && fail "the checks of the brief failed: $(cat "$L/NOGO_$RUN")"
  [ "$(date +%s)" -lt "$end" ] || fail "no GO_$RUN after 3 h (the checks of the brief)"
  sleep 20
done
log "GO_$RUN: $(cat "$L/GO_$RUN")"
# 1. the run folder and the code
CODE=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$CODE"' _ "$CF/box_train/$RUN/run.env"); C8=${CODE##*/}
# The elisa copy of the code: the snapshot of the brief ($CF/code_<sha8>, a detached worktree of the commit).
a=$(cd "$CF/$C8" && bash -c "$SUMS"); b=$(xa "cd $CODE && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$CODE md5 MISMATCH elisa $a box $b"
log "$CODE md5 match $a"
xa "[ ! -e $R ]" || fail "$R exists on the box"
cp -p "$W/oom_guard_box.sh" "$CF/box_train/$RUN/oom_guard.sh" || fail "no copy of oom_guard_box.sh"
timeout 600 rsync -a -e "ssh -p $BP $O" "$CF/box_train/$RUN/" "$B:$R/" < /dev/null || fail "rsync of the run folder"
a=$(cd "$CF/box_train/$RUN" && bash -c "$SUMS"); b=$(xa "cd $R && $SUMS")
[ -n "$b" ] && [ "$a" = "$b" ] || fail "$R md5 MISMATCH $a $b"
log "$R md5 match $a"
xa "echo 'run $RUN code $C8 $(git -C "$CF/$C8" rev-parse HEAD 2> /dev/null || echo "${C8#code_}") $(date -u +%FT%TZ) (start_bk.sh; base of setup_bk.sh, the Hub stream)' > $H/setup_done_$RUN" || fail "no setup_done"
# 2. the GPU
ALLOC=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_ALLOC_CONF"' _ "$CF/box_train/$RUN/run.env")
LA=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$TRAIN_LOOKAHEAD"' _ "$CF/box_train/$RUN/run.env")
got=$(xa "cd $R && source run.env && echo \"\$CUDA_VISIBLE_DEVICES|\$CUDA_DEVICE_ORDER|\$TRAIN_LOOKAHEAD|\$CODE|\$TRAIN_ALLOC_CONF\"")
[ "$got" = "$G|PCI_BUS_ID|$LA|$CODE|$ALLOC" ] || fail "run.env on the box: $got"
used=$(xa "nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | wc -l" | paste -sd' ')
[ "${used% *}" -lt 1000 ] 2> /dev/null && [ "${used#* }" = 0 ] || fail "GPU $G is not free: $used (MiB used, processes)"
log "GPU $G is free ($used: MiB used, processes); run.env: $got"
# 3. the trainer, the OOM guard and the puller
[ ! -e "$CF/logs/stop_pull_$RUN" ] || fail "a puller stop file exists"
xa "mkdir -p $R/logs && cd $R && setsid -f nohup bash supervise.sh >> logs/supervise.log 2>&1 < /dev/null && setsid -f nohup bash stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null && setsid -f nohup bash oom_guard.sh >> logs/oom_guard.log 2>&1 < /dev/null"
sleep 3
pids=$(xa "for p in \$(pgrep -f '^bash (supervise|stop_at|oom_guard)[.]sh'); do [ \"\$(readlink /proc/\$p/cwd)\" = $R ] && echo \$p; done" | paste -sd' ')
log "started on the box: supervise.sh, stop_at.sh and oom_guard.sh: $pids"
STOPS="$(seq -s ' ' 5 5 130)" S3_ARGS="--card cf-513 --keep-optimizer 10,20,40,80,130 --every-save --folder checkpoints" \
  MAX_HOURS=60 SLEEP=300 RUN=$RUN LABEL=$LABEL ID=$ID BOX=$B BOX_PORT=$BP CF=$CF \
  setsid -f nohup bash "$CF/tools_sigrege01/pull_box_v2.sh" >> "$CF/logs/pull_${RUN}.log" 2>&1 < /dev/null
log "elisa puller started (log $CF/logs/pull_${RUN}.log)"
printf '%s\t%s\t%s\t%s\n' "$LABEL" "-p $BP $B" "$RUN" "$pids" >> "$CF/boxes.tsv"
# 4. the sampler and the GPU of the trainer
scp -q -P "$BP" $O "$W/train_sampler.sh" "$B:$R/train_sampler.sh" || fail "no copy of train_sampler.sh"
xa "cd $R && setsid -f nohup bash train_sampler.sh $R $R/checkpoints/${RUN}_losses.csv $G 1200 >> logs/train_sampler.log 2>&1 < /dev/null"
pid=""; for i in $(seq 1 40); do
  pid=$(xa "cat $R/trainer.pid 2> /dev/null"); [ -n "$pid" ] && xa "kill -0 $pid" && break; sleep 15
done
[ -n "$pid" ] || fail "no trainer PID"
sleep 60
gpu=$(xa "tr '\\0' '\\n' < /proc/$pid/environ | grep -E '^(CUDA_VISIBLE_DEVICES|PYTORCH_CUDA_ALLOC_CONF)=' | sort | paste -sd' '; nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader | grep -c -x '$pid'" | paste -sd' ')
log "the trainer PID $pid: $gpu (the environment lines, and 1 when nvidia-smi of GPU $G lists the PID)"
want_env="CUDA_VISIBLE_DEVICES=$G${ALLOC:+ PYTORCH_CUDA_ALLOC_CONF=$ALLOC} 1"
[ "$gpu" = "$want_env" ] || fail "the trainer does not run on GPU $G with the allocator of run.env ('$want_env'): $gpu"
# 5. the first lines and the first steps
for i in $(seq 1 40); do xa "grep -q '^first batch' $R/logs/train.log" && break; xa "grep -q -i 'out of memory' $R/logs/train.log" && break; sleep 15; done
xa "grep -m 1 'run.sh: python3' $R/logs/train.log; grep -m 1 ' parameters, ' $R/logs/train.log; grep -m 1 '^first batch' $R/logs/train.log" > "$C"
log "the first lines: $(paste -sd'|' "$C" | cut -c1-600)"
FL=$(bash -c 'source "$1" > /dev/null 2>&1; printf %s "$FLAGS"' _ "$CF/box_train/$RUN/run.env")
WIN=$(sed -nE 's/.*--window ([0-9]+).*/\1/p' <<< "$FL"); BS=$(sed -nE 's/.*--batch-size ([0-9]+).*/\1/p' <<< "$FL")
case ${BS:-256} in   # the rows of a step: the shares of the 8k runs (phase 2 at batch 64)
  64) ROWS="53 real + 2 forked ARMA + 4 composite + 5 crossfade"; REAL=53 ;;
  256) ROWS="212 real + 8 forked ARMA + 16 composite + 20 crossfade"; REAL=212 ;;
  *) fail "no row shares for the batch ${BS:-256}" ;;
esac
grep -q -F " $ROWS + 0 triplet rows of $WIN values" "$C" || fail "the model line has not $ROWS rows of $WIN values"
grep -q -E "^first batch: .* of the $REAL GiftEvalPretrain rows" "$C" || fail "the first batch has not $REAL GiftEvalPretrain rows"
log "the model line ($ROWS rows of $WIN values) and the first batch: $REAL real rows"
want="first batch: 41 target rows, 12 past covariate rows, 0 padding rows of the 53 GiftEvalPretrain rows"
if grep -q -x -F "$want" "$C"; then echo "information: the first batch = the first batch of [E] and [E+Lrep] ($want)" >> "$C"
else echo "information: the first batch is NOT that of [E] and [E+Lrep] ($want): $(grep -m 1 '^first batch' "$C")" >> "$C"; ev "FIRST BATCH DIFFERS $RUN: $(grep -m 1 '^first batch' "$C")"; fi
log "$(tail -n 1 "$C")"
until [ "$(xa "tail -n 1 $R/logs/first_rows.tsv | cut -d' ' -f2")" -ge 700 ] 2> /dev/null; do
  if ! xa "kill -0 $pid"; then
    if xa "grep -q -i 'out of memory' $R/logs/train.log"; then
      ev "TRAINER OOM $RUN on $LABEL GPU $G: the trainer does not fit in the 32 GB of the GPU; the file stop is written (no new start): $(xa "grep -i -m 1 'out of memory' $R/logs/train.log" | cut -c1-240)"
      exit 2
    fi
    fail "the trainer ended: $(xa "tail -n 5 $R/logs/train.log" | paste -sd'|' | cut -c1-600)"
  fi
  sleep 30
done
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
log "end"
